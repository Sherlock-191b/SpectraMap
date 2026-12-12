# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

# The one-D window methods that stop early when no dataset is loaded.

import pytest

from spectramap.gui.one_d_window import OneDWindow

pytestmark = pytest.mark.gui


@pytest.fixture
def window(qtbot):
    widget = OneDWindow()
    qtbot.addWidget(widget)
    widget.analysis_state = object()
    widget.current_dataset = None

    return widget


def test_selecting_an_roi_needs_a_dataset(window):
    state = window.analysis_state

    assert window.set_roi(1.0, 2.0) is None and window.analysis_state is state


def test_fitting_needs_a_dataset(window):
    assert window.run_roi_fit({}) is None


def test_the_deconvolution_workbench_needs_a_dataset(window):
    assert window.open_deconvolution_workbench() is None and window.deconvolution_window is None


def test_an_accepted_deconvolution_needs_a_dataset(window):
    state = window.analysis_state

    assert window.accept_deconvolution_fit({"fit_result": object()}) is None and window.analysis_state is state
