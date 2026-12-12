# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The undo/redo history list and the quality-filter sliders."""

from types import SimpleNamespace

import pytest

from spectramap.gui.one_d_history_panel import OneDHistoryPanel
from spectramap.gui.quality_filter_panel import (
    DEFAULT_DETECTION_INDEX,
    DEFAULT_MINIMUM_R_SQUARED,
    DETECTION_LEVELS,
    QualityFilterPanel,
)

pytestmark = pytest.mark.gui

ACTIVE = "\u25cf"
INACTIVE = "\u25cb"


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))
    return received


@pytest.fixture
def history(qtbot):
    panel = OneDHistoryPanel()
    qtbot.addWidget(panel)
    return panel


@pytest.fixture
def quality(qtbot):
    panel = QualityFilterPanel()
    qtbot.addWidget(panel)
    return panel


def entries(*specs):
    return [{"timestamp": t, "action_name": a, "active": active} for t, a, active in specs]


class TestHistoryPanel:
    def test_initial_state(self, history):
        assert not history.undo_button.isEnabled() and not history.redo_button.isEnabled()
        assert history.summary_label.text() == "No workflow actions recorded."
        assert history.history_list.count() == 0
        assert (history.history_list.minimumHeight(), history.history_list.maximumHeight()) == (90, 135)

    @pytest.mark.parametrize("can_undo, can_redo", [(True, False), (False, True), (True, True), (0, 1)])
    def test_only_available_actions_are_enabled(self, history, can_undo, can_redo):
        history.set_undo_redo_state(can_undo, can_redo)

        assert history.undo_button.isEnabled() is bool(can_undo)
        assert history.redo_button.isEnabled() is bool(can_redo)

    def test_the_buttons_request_undo_and_redo(self, history):
        undo, redo = record(history.undo_requested), record(history.redo_requested)
        history.set_undo_redo_state(True, True)

        history.undo_button.click()
        history.redo_button.click()
        history.redo_button.click()

        assert undo == [()] and redo == [(), ()]

    def test_entries_are_listed_with_their_marker_and_the_current_one_is_selected(self, history):
        history.set_history_entries(entries(("10:00:01", "Load", False), ("10:00:05", "Fit", False), ("10:01:00", "Baseline", True)))

        texts = [history.history_list.item(i).text() for i in range(3)]

        assert texts == [f"{INACTIVE} 10:00:01  Load", f"{INACTIVE} 10:00:05  Fit", f"{ACTIVE} 10:01:00  Baseline"]
        assert history.history_list.item(2).toolTip() == "Current analysis state"
        assert history.history_list.item(0).toolTip() == ""
        assert history.summary_label.text() == "3 workflow state(s)"
        assert history.history_list.currentRow() == 2

    def test_without_an_active_entry_nothing_is_selected(self, history):
        history.set_history_entries(entries(("10:00:01", "Load", False)))

        assert history.history_list.count() == 1 and history.history_list.currentRow() == -1

    def test_missing_fields_default_to_blank_and_inactive(self, history):
        history.set_history_entries([{}])

        assert history.history_list.item(0).text() == f"{INACTIVE}   "

    def test_an_empty_list_clears_the_panel(self, history):
        history.set_history_entries(entries(("10:00:01", "Load", True)))

        history.set_history_entries([])

        assert history.history_list.count() == 0
        assert history.summary_label.text() == "No workflow actions recorded."

    def test_a_new_list_replaces_the_old_one(self, history):
        history.set_history_entries(entries(("a", "one", False), ("b", "two", True)))

        history.set_history_entries(entries(("c", "three", True)))

        assert history.history_list.count() == 1 and history.summary_label.text() == "1 workflow state(s)"


class TestQualityFilterPanel:
    def test_defaults(self, quality):
        assert quality.title() == "Quality filters"
        assert DETECTION_LEVELS[DEFAULT_DETECTION_INDEX] == (0.01, "99%")
        assert quality.detection_limit() == 0.01 and quality.minimum_r_squared() == pytest.approx(DEFAULT_MINIMUM_R_SQUARED)
        assert not quality.valid_only_check.isChecked()
        assert (quality.detection_slider.minimum(), quality.detection_slider.maximum()) == (0, len(DETECTION_LEVELS) - 1)
        assert (quality.r_squared_slider.minimum(), quality.r_squared_slider.maximum()) == (0, 100)
        assert quality.summary_label.text() == "No map yet."
        assert quality.detection_label.text() == "Detection confidence: 99% (false-discovery rate \u2264 1%)"
        assert quality.r_squared_label.text() == "Minimum R\u00b2: 0.90"

    def test_the_initial_values_come_from_the_plot_settings(self, qtbot):
        settings = SimpleNamespace(detection_q_limit=0.05, minimum_r_squared=0.8, show_valid_only=True)
        panel = QualityFilterPanel(settings)
        qtbot.addWidget(panel)

        assert panel.detection_limit() == 0.05 and panel.minimum_r_squared() == pytest.approx(0.8)
        assert panel.valid_only_check.isChecked()
        assert panel.detection_label.text() == "Detection confidence: 95% (false-discovery rate \u2264 5%)"

    def test_a_missing_r_squared_means_no_threshold(self, qtbot):
        panel = QualityFilterPanel(SimpleNamespace(minimum_r_squared=0.0))
        qtbot.addWidget(panel)

        assert panel.minimum_r_squared() == 0.0 and panel.r_squared_label.text() == "Minimum R\u00b2: 0.00"

    @pytest.mark.parametrize("limit, index", [(None, 3), (0.10, 0), (0.0001, 6), (0.07, 1), (0.0035, 4), (5.0, 0), (0.0, 6)])
    def test_a_limit_selects_the_nearest_level(self, limit, index):
        assert QualityFilterPanel._index_for_limit(limit) == index

    def test_moving_the_detection_slider_announces_the_limit_and_updates_the_label(self, quality):
        received = record(quality.detection_limit_changed)

        quality.detection_slider.setValue(5)

        assert received == [(0.001,)]
        assert quality.detection_label.text() == "Detection confidence: 99.9% (false-discovery rate \u2264 0.1%)"

    def test_moving_the_r_squared_slider_announces_the_value_and_updates_the_label(self, quality):
        received = record(quality.minimum_r_squared_changed)

        quality.r_squared_slider.setValue(70)

        assert received == [(0.7,)] and quality.r_squared_label.text() == "Minimum R\u00b2: 0.70"

    def test_the_checkbox_announces_its_state(self, quality):
        received = record(quality.valid_only_changed)

        quality.valid_only_check.setChecked(True)
        quality.valid_only_check.setChecked(False)

        assert received == [(True,), (False,)]

    def test_reset_restores_every_filter(self, qtbot):
        settings = SimpleNamespace(detection_q_limit=0.001, minimum_r_squared=0.2, show_valid_only=True)
        panel = QualityFilterPanel(settings)
        qtbot.addWidget(panel)

        panel.reset_to_defaults()

        assert panel.detection_limit() == 0.01 and panel.minimum_r_squared() == pytest.approx(0.9)
        assert not panel.valid_only_check.isChecked()

    def test_the_reset_button_resets(self, quality):
        quality.r_squared_slider.setValue(10)

        quality.defaults_button.click()

        assert quality.minimum_r_squared() == pytest.approx(0.9)

    def test_without_detection_data_the_confidence_slider_is_disabled(self, quality):
        quality.set_detection_available(False)

        assert not quality.detection_slider.isEnabled()
        assert quality.detection_label.text() == "Detection confidence: not available for this map"

        quality.set_detection_available(True)

        assert quality.detection_slider.isEnabled()
        assert quality.detection_label.text().startswith("Detection confidence: 99%")

    def test_the_summary_reports_the_pixel_counts(self, quality):
        summary = dict(shown=5, total=10, no_peak=1, failed=2, hidden_by_r_squared=3, hidden_by_confidence=4, masked=5)

        quality.set_summary(summary)

        assert quality.summary_label.text() == (
            "Shown 5 of 10 pixels. No peak: 1. Failed: 2. Hidden by R\u00b2: 3. "
            "Hidden by confidence: 4. Masked: 5."
        )

        quality.set_summary(None)

        assert quality.summary_label.text() == "No map yet."
