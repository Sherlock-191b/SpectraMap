# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The Data shown choice of the overlay window and the scaling window."""

from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.figure import Figure

from spectramap.core.overlay_selection import OverlaySelection
from spectramap.gui import overlay_window as module
from spectramap.gui.overlay_fits import _normalization_terms, prepared_fits
from spectramap.gui.overlay_window import DATA_RANGES, OverlayWindow
from spectramap.visualization.overlay_style import (
    NORMALIZATIONS,
    OverlayStyle,
    prepared_curves,
    fit_y_to_x_window,
    scaling_basis,
)

pytestmark = pytest.mark.gui

X = np.linspace(0.0, 100.0, 101)
Y = 0.2 + 0.8 * np.exp(-(((X - 50.0) / 5.0) ** 2))
ROI = (30.0, 70.0)


def spectrum(row, column):
    return X, Y.copy()


def fit(row, column):
    return {"x": X, "total": Y.copy(), "baseline": np.full(X.size, 0.2), "components": [Y - 0.2]}


def entry():
    return SimpleNamespace(row=0, column=0, color="#336699", label="A")


def make_window(qtbot, with_range=True, with_fit=False):
    selection = OverlaySelection()
    selection.toggle_pixel(0, 0, 0.0, 0.0)
    window = OverlayWindow(
        selection,
        spectrum,
        x_label="X",
        picker_adapter=SimpleNamespace(),
        range_provider=(lambda row, column: ROI) if with_range else None,
        fit_provider=fit if with_fit else None,
    )
    qtbot.addWidget(window)
    window.axes_group.setChecked(True)

    return window


def drawn(window):
    line = window.axes.get_lines()[0]

    return np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)


class TestTheChoice:
    def test_the_choice_starts_on_roi_and_sits_with_the_axis_limits(self, qtbot):
        window = make_window(qtbot)

        assert [window.data_range_combo.itemText(i) for i in range(window.data_range_combo.count())] == list(DATA_RANGES)
        assert window.data_range_combo.currentText() == "ROI" and window.data_range_combo.isEnabled()
        assert window.axes_group.isAncestorOf(window.data_range_combo)

    def test_without_roi_information_the_data_is_entire(self, qtbot):
        window = make_window(qtbot, with_range=False, with_fit=True)

        assert not window.data_range_combo.isEnabled() and window.data_range_combo.currentText() == "Entire data"
        assert window._plotted_spectrum(0, 0)[0].size == X.size and window._plotted_fit(0, 0)["x"].size == X.size

    def test_the_roi_cuts_the_spectrum_and_entire_data_does_not(self, qtbot):
        window = make_window(qtbot)
        window.refresh_plot()

        assert drawn(window)[0].min() >= ROI[0] and drawn(window)[0].max() <= ROI[1]

        window.data_range_combo.setCurrentText("Entire data")

        assert drawn(window)[0].size == X.size

    @pytest.mark.parametrize("mode", ["ROI", "Entire data"])
    def test_the_fit_stays_inside_the_roi_in_both_modes(self, qtbot, mode):
        window = make_window(qtbot, with_fit=True)
        window.data_range_combo.setCurrentText(mode)

        result = window._plotted_fit(0, 0)

        assert result["x"].min() >= ROI[0] and result["x"].max() <= ROI[1]
        assert result["total"].size == result["x"].size == result["components"][0].size

    def test_the_choice_changes_the_data_signature(self, qtbot):
        window = make_window(qtbot)
        before = window._data_signature()

        window.data_range_combo.setCurrentText("Entire data")

        assert window._data_signature() != before

    def test_resetting_the_style_leaves_the_choice_alone(self, qtbot):
        window = make_window(qtbot)
        window.data_range_combo.setCurrentText("Entire data")

        window._reset_style()

        assert window.data_range_combo.currentText() == "Entire data"

    def test_a_new_window_starts_on_roi_again(self, qtbot):
        first = make_window(qtbot)
        first.data_range_combo.setCurrentText("Entire data")

        assert make_window(qtbot).data_range_combo.currentText() == "ROI"

    def test_the_csv_names_the_choice(self, qtbot, monkeypatch, tmp_path):
        path = tmp_path / "overlay.csv"

        class FakeDialog:
            @staticmethod
            def getSaveFileName(*args):
                return str(path), ""

        monkeypatch.setattr(module, "QFileDialog", FakeDialog)
        window = make_window(qtbot)
        window.data_range_combo.setCurrentText("Entire data")

        window.export_csv()

        assert "# Data shown: Entire data" in path.read_text(encoding="utf-8").splitlines()


class TestScalingFollowsTheLimits:
    def limited(self, window, low, high):
        window.normalization_combo.setCurrentText(NORMALIZATIONS[1])
        window.x_min_edit.setText(low)
        window.x_max_edit.setText(high)
        window.refresh_plot()

        return drawn(window)

    def test_the_roi_is_scaled_on_its_own_without_limits(self, qtbot):
        window = make_window(qtbot)
        window.normalization_combo.setCurrentText(NORMALIZATIONS[1])
        window.refresh_plot()

        assert drawn(window)[1].max() == pytest.approx(1.0)

    def test_entire_data_is_scaled_on_the_points_inside_the_limits(self, qtbot):
        window = make_window(qtbot)
        window.data_range_combo.setCurrentText("Entire data")

        x, y = self.limited(window, "0", "40")

        assert y[x <= 40].max() == pytest.approx(1.0) and y.max() > 1.5

    def test_the_roi_is_scaled_on_the_points_inside_the_limits(self, qtbot):
        window = make_window(qtbot)

        x, y = self.limited(window, "0", "40")

        assert x.min() >= ROI[0] and y[x <= 40].max() == pytest.approx(1.0)

    def test_changing_the_limits_afterwards_rescales(self, qtbot):
        window = make_window(qtbot)
        window.data_range_combo.setCurrentText("Entire data")
        window.normalization_combo.setCurrentText(NORMALIZATIONS[1])

        window.refresh_plot()
        assert drawn(window)[1].max() == pytest.approx(1.0)

        x, y = self.limited(window, "0", "40")

        assert y.max() > 1.5


class TestScalingBasis:
    style = OverlayStyle

    def test_without_limits_every_finite_point_counts(self):
        y = np.array([1.0, np.nan, 3.0, np.inf])

        assert scaling_basis(np.arange(4.0), y, self.style()).tolist() == [1.0, 3.0]

    def test_only_the_points_inside_the_limits_count(self):
        assert scaling_basis(X, Y, self.style(x_min=0.0, x_max=10.0)).size == 11

    def test_one_sided_and_reversed_limits_work(self):
        assert scaling_basis(X, Y, self.style(x_min=90.0)).size == 11
        assert scaling_basis(X, Y, self.style(x_max=10.0)).size == 11
        assert scaling_basis(X, Y, self.style(x_min=10.0, x_max=0.0)).size == 11

    def test_limits_that_exclude_everything_fall_back_to_all_points(self):
        assert scaling_basis(X, Y, self.style(x_min=500.0, x_max=600.0)).size == X.size

    def test_equal_limits_and_mismatched_lengths_are_ignored(self):
        assert scaling_basis(X, Y, self.style(x_min=5.0, x_max=5.0)).size == X.size
        assert scaling_basis(X[:10], Y, self.style(x_min=0.0, x_max=10.0)).size == Y.size

    def test_a_style_without_limits_is_accepted(self):
        assert scaling_basis(X, Y, SimpleNamespace()).size == X.size

    def test_curves_and_fits_share_the_same_scaling(self):
        style = OverlayStyle(normalization=NORMALIZATIONS[1], x_min=0.0, x_max=40.0, offset=0.5)
        curves = prepared_curves([entry()], lambda r, c: (X, Y.copy()), style)
        fits = prepared_fits([entry()], lambda r, c: (X, Y.copy()), fit, style)

        assert np.allclose(fits[0][2], curves[0][2])

    def test_the_terms_use_the_limits_when_given_the_x_values(self):
        style = OverlayStyle(normalization=NORMALIZATIONS[1], x_min=0.0, x_max=40.0)

        assert _normalization_terms(Y, style, X)[1] == pytest.approx(1.0 / Y[40])
        assert _normalization_terms(Y, style)[1] == pytest.approx(1.0 / Y.max())


class TestAutomaticYRange:
    def limited(self, window, low="0", high="40"):
        window.x_min_edit.setText(low)
        window.x_max_edit.setText(high)
        window.refresh_plot()

        return window.axes.get_ylim()

    def test_y_fits_only_the_visible_points(self, qtbot):
        window = make_window(qtbot)
        window.data_range_combo.setCurrentText("Entire data")

        low, high = self.limited(window)

        assert low < 0.2 and high < 0.3

    def test_y_fits_the_roi_points_inside_the_limits(self, qtbot):
        low, high = self.limited(make_window(qtbot))

        assert high < 0.3

    def test_y_fits_everything_without_x_limits(self, qtbot):
        window = make_window(qtbot)
        window.data_range_combo.setCurrentText("Entire data")
        window.refresh_plot()

        assert window.axes.get_ylim()[1] > 1.0

    def test_fit_curves_are_included(self, qtbot):
        low, high = self.limited(make_window(qtbot, with_fit=True))

        assert high < 0.3

    def test_typed_y_limits_are_kept(self, qtbot):
        window = make_window(qtbot)
        window.y_min_edit.setText("0")
        window.y_max_edit.setText("5")

        assert self.limited(window) == (0.0, 5.0)

    def test_one_typed_y_limit_is_kept_and_the_other_is_automatic(self, qtbot):
        window = make_window(qtbot)
        window.data_range_combo.setCurrentText("Entire data")
        window.y_max_edit.setText("5")

        low, high = self.limited(window)

        assert high == 5.0 and low < 0.2


class TestFitYToXWindow:
    def axes(self, x, y, limits=(0.0, 2.0)):
        axes = Figure().add_subplot()
        axes.plot(x, y)
        axes.set_xlim(*limits)

        return axes

    def test_nothing_changes_without_usable_x_limits(self):
        axes = self.axes([0, 1, 10], [1, 2, 100])
        before = axes.get_ylim()

        fit_y_to_x_window(axes, OverlayStyle())
        fit_y_to_x_window(axes, OverlayStyle(x_min=1.0, x_max=1.0))
        fit_y_to_x_window(axes, SimpleNamespace())

        assert axes.get_ylim() == before

    def test_points_outside_the_limits_are_ignored(self):
        axes = self.axes([0, 1, 10], [1, 2, 100])

        fit_y_to_x_window(axes, OverlayStyle(x_min=0.0, x_max=2.0))

        assert axes.get_ylim() == pytest.approx((0.95, 2.05))

    def test_filled_areas_are_included(self):
        axes = self.axes([0, 1, 2], [1, 2, 3])
        axes.fill_between([0, 1, 2], 0, [1, 2, 3])

        fit_y_to_x_window(axes, OverlayStyle(x_min=0.0, x_max=2.0))

        assert axes.get_ylim()[0] < 0.0

    def test_a_constant_curve_gets_a_margin(self):
        flat = self.axes([0, 1, 2], [2, 2, 2])
        zero = self.axes([0, 1, 2], [0, 0, 0])

        fit_y_to_x_window(flat, OverlayStyle(x_min=0.0, x_max=2.0))
        fit_y_to_x_window(zero, OverlayStyle(x_min=0.0, x_max=2.0))

        assert flat.get_ylim() == pytest.approx((1.9, 2.1)) and zero.get_ylim() == pytest.approx((-1.0, 1.0))

    def test_a_window_without_points_changes_nothing(self):
        axes = self.axes([10, 11], [5, 6])
        before = axes.get_ylim()

        fit_y_to_x_window(axes, OverlayStyle(x_min=0.0, x_max=2.0))

        assert axes.get_ylim() == before

    def test_typed_y_limits_are_respected(self):
        both = self.axes([0, 1, 10], [1, 2, 100])
        before = both.get_ylim()
        one = self.axes([0, 1, 10], [1, 2, 100])

        fit_y_to_x_window(both, OverlayStyle(x_min=0.0, x_max=2.0, y_min=0.0, y_max=9.0))
        fit_y_to_x_window(one, OverlayStyle(x_min=0.0, x_max=2.0, y_max=9.0))

        assert both.get_ylim() == before
        assert one.get_ylim() == pytest.approx((0.95, 9.0))

    def test_a_typed_minimum_above_the_automatic_maximum_is_ignored(self):
        axes = self.axes([0, 1, 2], [1, 2, 3])
        before = axes.get_ylim()

        fit_y_to_x_window(axes, OverlayStyle(x_min=0.0, x_max=2.0, y_min=50.0))

        assert axes.get_ylim() == before


class TestOtherCollections:
    def test_collections_that_are_not_filled_areas_are_ignored(self):
        axes = Figure().add_subplot()
        axes.plot([0, 1, 2], [1, 2, 3])
        axes.scatter([1.0], [100.0])
        axes.set_xlim(0.0, 2.0)

        fit_y_to_x_window(axes, OverlayStyle(x_min=0.0, x_max=2.0))

        assert axes.get_ylim()[1] < 4.0
