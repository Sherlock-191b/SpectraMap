# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The three-panel plot of one pixel: ROI fit, zoom around the peak, residual."""

import matplotlib

import numpy as np
import pytest

from spectramap.core.data_models import PixelSelection, SingleFitResult
from spectramap.gui.fill_style import VIEW_COMPONENTS, VIEW_FIT, VIEW_ORIGINAL, FillSettings
from spectramap.gui.pixel_plot_canvas import PixelPlotCanvas

pytestmark = pytest.mark.gui

X = np.linspace(0.0, 10.0, 101)
RAW = 5.0 * np.exp(-(((X - 5.0) / 1.0) ** 2)) + 1.0


DEFAULT = object()


def selection(fitted=DEFAULT, residual=DEFAULT, **fit_values):
    outside = (X < 3.0) | (X > 7.0)

    if fitted is DEFAULT:
        fitted = RAW.copy()
        fitted[outside] = np.nan

    if residual is DEFAULT:
        residual = None if fitted is None else RAW - fitted

    values = dict(
        peak_position=5.0, fwhm=1.0, baseline=0.0, baseline_slope=0.0, baseline_curvature=0.0,
        fit_minimum=3.0, fit_maximum=7.0,
    )
    values.update(fit_values)

    return PixelSelection(
        row_index=0, column_index=1, x_position=0.5, y_position=0.5, raw_spectrum=RAW.copy(),
        fitted_spectrum=fitted, residual=residual, fit_result=SingleFitResult(**values),
    )


@pytest.fixture
def canvas(qtbot):
    widget = PixelPlotCanvas(X)
    qtbot.addWidget(widget)
    return widget


def texts(axes):
    return [text.get_text() for text in axes.texts]


class TestPlotPixel:
    def test_the_three_panels_have_their_titles(self, canvas):
        canvas.plot_pixel(selection())

        assert [axes.get_title() for axes in canvas.axes] == ["ROI Fitted Spectrum", "Zoomed Spectrum", "Residual Spectrum"]
        assert all(axes.get_xlabel() == "" and axes.get_ylabel() == "" for axes in canvas.axes)

    def test_the_roi_panel_covers_the_range_where_the_fit_exists(self, canvas):
        canvas.plot_pixel(selection())

        fitted_x = X[~np.isnan(selection().fitted_spectrum)]

        assert canvas.axes[0].get_xlim() == pytest.approx((fitted_x.min(), fitted_x.max()))
        assert len(canvas.raw_artist.get_xdata()) == fitted_x.size
        assert [line.get_label() for line in canvas.axes[0].lines] == ["Raw", "Fit"]
        assert canvas.fit_artist.get_label() == "Fit"

    def test_the_zoom_panel_spans_three_widths_either_side_of_the_peak(self, canvas):
        canvas.plot_pixel(selection())

        assert canvas.axes[1].get_xlim() == pytest.approx((2.0, 8.0))
        assert [line.get_label() for line in canvas.axes[1].lines] == ["Raw", "Fit"]

    def test_the_residual_panel_shows_points_and_a_zero_line(self, canvas):
        canvas.plot_pixel(selection())

        fitted_x = X[~np.isnan(selection().fitted_spectrum)]

        assert canvas.axes[2].get_xlim() == pytest.approx((fitted_x.min(), fitted_x.max()))
        assert canvas.residual_artist.get_label() == "Residual"
        assert len(canvas.axes[2].lines) == 2 and list(canvas.axes[2].lines[1].get_ydata()) == [0.0, 0.0]

    def test_a_mismatched_spectrum_is_an_error(self, canvas):
        bad = selection()
        bad.raw_spectrum = RAW[:10]

        with pytest.raises(ValueError, match="same length"):
            canvas.plot_pixel(bad)

    def test_plotting_again_replaces_the_previous_curves(self, canvas):
        canvas.plot_pixel(selection())

        canvas.plot_pixel(selection())

        assert len(canvas.axes[0].lines) == 2 and canvas.pixel_selection is not None

    def test_a_selection_given_at_construction_is_plotted(self, qtbot):
        widget = PixelPlotCanvas(X, selection())
        qtbot.addWidget(widget)

        assert widget.axes[0].get_title() == "ROI Fitted Spectrum" and widget.raw_artist is not None

    def test_the_axis_is_flattened_to_floats(self, qtbot):
        widget = PixelPlotCanvas([[1, 2, 3]])
        qtbot.addWidget(widget)

        assert widget.spectral_axis.tolist() == [1.0, 2.0, 3.0]


class TestMissingInformation:
    @pytest.mark.parametrize("fit_values", [
        dict(peak_position=None),
        dict(fwhm=None),
        dict(fwhm=0.0),
        dict(fwhm=-1.0),
        dict(peak_position=np.nan),
        dict(fwhm=np.inf * 0),
        dict(fwhm=0.0001),
    ])
    def test_no_usable_peak_means_no_zoom(self, canvas, fit_values):
        canvas.plot_pixel(selection(**fit_values))

        assert "No valid fitted peak available" in texts(canvas.axes[1])
        assert len(canvas.axes[1].lines) == 0

    def test_without_a_fitted_curve_only_the_raw_data_is_shown(self, canvas):
        canvas.plot_pixel(selection(fitted=None))

        assert canvas.fit_artist is None and "No valid fitted peak available" in texts(canvas.axes[1])
        assert [line.get_label() for line in canvas.axes[0].lines] == ["Raw"]
        assert "Residual unavailable" in texts(canvas.axes[2])

    def test_a_fitted_curve_of_the_wrong_length_is_ignored(self, canvas):
        canvas.plot_pixel(selection(fitted=np.ones(5), residual=None))

        assert canvas.fit_artist is None

    def test_a_residual_with_fewer_than_two_values_is_unavailable(self, canvas):
        residual = np.full(X.size, np.nan)
        residual[40] = 1.0

        canvas.plot_pixel(selection(residual=residual))

        assert "Residual unavailable" in texts(canvas.axes[2]) and canvas.residual_artist is None

    def test_a_fit_covering_less_than_two_zoom_points_has_no_zoom(self, canvas):
        fitted = np.full(X.size, np.nan)
        fitted[48:50] = 1.0
        fitted[50] = 1.0

        canvas.plot_pixel(selection(fitted=fitted, peak_position=9.0, fwhm=0.01))

        assert "No valid fitted peak available" in texts(canvas.axes[1])


class TestRoiMask:
    def test_the_fitted_values_define_the_range(self, canvas):
        fitted = np.full(X.size, np.nan)
        fitted[10:20] = 1.0

        assert np.flatnonzero(canvas._roi_mask(X, SingleFitResult(), fitted)).tolist() == list(range(10, 20))

    @pytest.mark.parametrize("minimum, maximum", [(2.0, 4.0), (4.0, 2.0)])
    def test_otherwise_the_stored_fit_limits_are_used_in_either_order(self, canvas, minimum, maximum):
        fit_result = SingleFitResult(fit_minimum=minimum, fit_maximum=maximum)

        mask = canvas._roi_mask(X, fit_result, None)

        assert X[mask].min() >= 2.0 - 1e-9 and X[mask].max() <= 4.0 + 1e-9 and mask.sum() > 2

    def test_then_the_stored_roi_bounds(self, canvas):
        canvas.roi_bounds = (6.0, 5.0)

        mask = canvas._roi_mask(X, SingleFitResult(), None)

        assert X[mask].min() >= 5.0 - 1e-9 and X[mask].max() <= 6.0 + 1e-9

    def test_finally_everything(self, canvas):
        assert canvas._roi_mask(X, SingleFitResult(), None).all()

    def test_limits_that_hold_too_few_points_are_skipped(self, canvas):
        fit_result = SingleFitResult(fit_minimum=2.01, fit_maximum=2.02)

        assert canvas._roi_mask(X, fit_result, None).all()

    def test_a_single_finite_fitted_value_is_not_enough(self, canvas):
        fitted = np.full(X.size, np.nan)
        fitted[5] = 1.0

        assert canvas._roi_mask(X, SingleFitResult(), fitted).all()


class TestHelpers:
    @pytest.mark.parametrize("values, size, expected", [
        (None, 3, None),
        ([1, 2], 3, None),
        ([[1.0], [2.0], [3.0]], 3, [1.0, 2.0, 3.0]),
    ])
    def test_optional_arrays_must_have_the_expected_size(self, values, size, expected):
        result = PixelPlotCanvas._normalise_optional_array(values, size)

        assert (result is None) if expected is None else result.tolist() == expected

    @pytest.mark.parametrize("value, expected", [(None, 0.0), (np.nan, 0.0), (np.inf, 0.0), (1.5, 1.5)])
    def test_finite_or_zero(self, value, expected):
        assert PixelPlotCanvas._finite_or_zero(value) == expected

    def test_clearing_forgets_all_artists(self, canvas):
        canvas.plot_pixel(selection())

        canvas.clear_plot()

        assert canvas.raw_artist is None and canvas.fit_artist is None and canvas.residual_artist is None
        assert all(len(axes.lines) == 0 for axes in canvas.axes)


class TestFillAndView:
    def provider(self, view, mode="Off", baseline="Constant"):
        return lambda: (FillSettings(mode=mode, view=view), baseline)

    def test_the_fit_is_visible_without_a_provider(self, canvas):
        assert canvas._fit_visible() is True

    @pytest.mark.parametrize("view, visible", [(VIEW_ORIGINAL, False), (VIEW_FIT, True), (VIEW_COMPONENTS, True)])
    def test_the_view_decides_whether_the_fit_is_shown(self, canvas, view, visible):
        canvas.fill_provider = self.provider(view)

        assert canvas._fit_visible() is visible

    def test_the_original_data_view_hides_the_fit_curve(self, canvas):
        canvas.fill_provider = self.provider(VIEW_ORIGINAL)

        canvas.plot_pixel(selection())

        assert canvas.fit_artist is None
        assert [line.get_label() for line in canvas.axes[0].lines] == ["Raw"]
        assert [line.get_label() for line in canvas.axes[1].lines] == ["Raw"]

    def test_no_fill_by_default(self, canvas):
        canvas.plot_pixel(selection())

        assert all(len(axes.collections) == 0 for axes in canvas.axes)

    @pytest.mark.parametrize("mode", ["Total fit", "Components", "Both"])
    def test_the_fill_is_drawn_under_the_fit_in_the_roi_and_zoom_panels(self, canvas, mode):
        canvas.fill_provider = self.provider(VIEW_COMPONENTS, mode)

        canvas.plot_pixel(selection())

        assert len(canvas.axes[0].collections) >= 1 and len(canvas.axes[1].collections) >= 1
        assert len(canvas.axes[2].collections) == 0

    def test_a_fit_only_view_fills_the_total(self, canvas):
        canvas.fill_provider = self.provider(VIEW_FIT, "Components")

        canvas.plot_pixel(selection())

        assert len(canvas.axes[0].collections) == 1

    def test_an_unknown_baseline_type_skips_the_fill(self, canvas):
        canvas.fill_provider = self.provider(VIEW_FIT, "Total fit", baseline="Not a baseline")

        canvas.plot_pixel(selection())

        assert all(len(axes.collections) == 0 for axes in canvas.axes)

    @pytest.mark.parametrize("fit_values", [dict(peak_position=None), dict(peak_position=np.nan)])
    def test_without_a_peak_position_nothing_is_filled(self, canvas, fit_values):
        canvas.fill_provider = self.provider(VIEW_FIT, "Total fit")

        canvas.plot_pixel(selection(**fit_values))

        assert len(canvas.axes[0].collections) == 0
