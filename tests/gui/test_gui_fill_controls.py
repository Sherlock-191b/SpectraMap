# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The shared view / fill / opacity control group."""

import pytest
from PySide6.QtWidgets import QComboBox

from spectramap.gui.fill_style import (
    FILL_MODES,
    VIEW_COMPONENTS,
    VIEW_FIT,
    VIEW_MODES,
    VIEW_ORIGINAL,
    FillControls,
    FillSettings,
)

pytestmark = pytest.mark.gui


def items(combo: QComboBox):
    return [combo.itemText(index) for index in range(combo.count())]


@pytest.fixture
def controls(qtbot):
    widget = FillControls()
    qtbot.addWidget(widget)
    return widget


def count_changes(widget):
    received = []
    widget.changed.connect(lambda: received.append(True))
    return received


class TestFillControls:
    def test_defaults_and_choices(self, controls):
        assert controls.title() == "Plot view and fill"
        assert items(controls.view_combo) == list(VIEW_MODES)
        assert items(controls.mode_combo) == list(FILL_MODES)
        assert controls.settings() == FillSettings(mode="Off", opacity=0.25, view=VIEW_ORIGINAL)

    def test_the_opacity_spin_box_limits(self, controls):
        spin = controls.opacity_spin

        assert (spin.minimum(), spin.maximum(), spin.singleStep(), spin.decimals()) == (0.05, 1.0, 0.05, 2)

        spin.setValue(0.01)

        assert controls.settings().opacity == pytest.approx(0.05)

    def test_without_a_fit_in_the_view_the_fill_controls_are_disabled(self, controls):
        assert not controls.mode_combo.isEnabled() and not controls.opacity_spin.isEnabled()

    def test_a_fit_view_enables_the_mode_and_a_mode_enables_the_opacity(self, qtbot):
        widget = FillControls(view=VIEW_FIT)
        qtbot.addWidget(widget)

        assert widget.mode_combo.isEnabled() and not widget.opacity_spin.isEnabled()

        widget.mode_combo.setCurrentText("Components")

        assert widget.opacity_spin.isEnabled()

        widget.mode_combo.setCurrentText("Off")

        assert not widget.opacity_spin.isEnabled()

    def test_going_back_to_the_original_view_disables_everything_again(self, qtbot):
        widget = FillControls(view=VIEW_COMPONENTS)
        qtbot.addWidget(widget)
        widget.mode_combo.setCurrentText("Both")

        widget.view_combo.setCurrentText(VIEW_ORIGINAL)

        assert not widget.mode_combo.isEnabled() and not widget.opacity_spin.isEnabled()

    @pytest.mark.parametrize("change", [
        lambda c: c.view_combo.setCurrentText(VIEW_FIT),
        lambda c: c.mode_combo.setCurrentText("Both"),
        lambda c: c.opacity_spin.setValue(0.5),
    ])
    def test_every_user_change_is_announced_once(self, controls, change):
        received = count_changes(controls)

        change(controls)

        assert received == [True]

    def test_set_view_selects_silently_and_refreshes_what_is_enabled(self, controls):
        received = count_changes(controls)

        controls.set_view(VIEW_COMPONENTS)

        assert received == []
        assert controls.settings().view == VIEW_COMPONENTS and controls.mode_combo.isEnabled()

    def test_set_view_ignores_unknown_views(self, controls):
        controls.set_view("not a view")

        assert controls.settings().view == VIEW_ORIGINAL

    def test_settings_report_what_was_chosen(self, controls):
        controls.view_combo.setCurrentText(VIEW_COMPONENTS)
        controls.mode_combo.setCurrentText("Total fit")
        controls.opacity_spin.setValue(0.6)

        assert controls.settings() == FillSettings(mode="Total fit", opacity=pytest.approx(0.6), view=VIEW_COMPONENTS)
