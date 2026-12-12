# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Fit curves for the overlay window: providers, normalisation, stacking and drawing."""

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spectramap.analysis import two_d_deconvolution
from spectramap.gui import overlay_fits as module
from spectramap.gui.fill_style import VIEW_COMPONENTS, VIEW_FIT, VIEW_ORIGINAL, FillSettings
from spectramap.gui.overlay_fits import (
    _deconvolution_fit,
    _finite_or_zero,
    _mix,
    _normalization_terms,
    _pixel_axis,
    _single_peak_fit,
    draw_overlay_fits,
    make_fit_provider,
    prepared_fits,
)
from spectramap.visualization.overlay_style import NORMALIZATIONS

X = np.linspace(0.0, 10.0, 11)


def style(normalization=NORMALIZATIONS[0], offset=0.0, line_width=1.2):
    return SimpleNamespace(normalization=normalization, offset=offset, line_width=line_width)


class TestHelpers:
    def test_the_axis_is_the_calibrated_one_of_the_pixel_when_available(self):
        calibrated = np.arange(24.0).reshape(2, 3, 4)
        dataset = SimpleNamespace(
            is_calibrated=True,
            calibrated_dataset=SimpleNamespace(calibrated_axes=calibrated),
            spectral_dataset=SimpleNamespace(spectral_axis=np.arange(4.0)),
        )

        assert _pixel_axis(dataset, 1, 2).tolist() == [20.0, 21.0, 22.0, 23.0]

    @pytest.mark.parametrize("calibrated, calibrated_dataset", [(False, SimpleNamespace(calibrated_axes=None)), (True, None)])
    def test_otherwise_the_raw_axis_is_used(self, calibrated, calibrated_dataset):
        dataset = SimpleNamespace(
            is_calibrated=calibrated,
            calibrated_dataset=calibrated_dataset,
            spectral_dataset=SimpleNamespace(spectral_axis=[[1, 2, 3]]),
        )

        assert _pixel_axis(dataset, 0, 0).tolist() == [1.0, 2.0, 3.0]

    @pytest.mark.parametrize("value, expected", [(None, 0.0), (np.nan, 0.0), (np.inf, 0.0), (2.5, 2.5), ("3", 3.0)])
    def test_finite_or_zero(self, value, expected):
        assert _finite_or_zero(value) == expected

    def test_mixing_a_colour_towards_white_or_black(self):
        assert _mix("#000000", "white", 0.5) == pytest.approx((0.5, 0.5, 0.5))
        assert _mix("#ffffff", "black", 0.25) == pytest.approx((0.75, 0.75, 0.75))
        assert _mix("#ff0000", "white", 0.0) == pytest.approx((1.0, 0.0, 0.0))
        assert _mix("#ff0000", "black", 1.0) == pytest.approx((0.0, 0.0, 0.0))


def gaussian_component(x, component, center, fwhm, amplitude):
    return amplitude * np.exp(-(((x - center) / fwhm) ** 2))


class TestDeconvolutionFit:
    @pytest.fixture(autouse=True)
    def stub_curve(self, monkeypatch):
        monkeypatch.setattr(two_d_deconvolution, "_component_curve", gaussian_component)

    def maps(self, positions=(3.0, 7.0), fwhms=(1.0, 1.0), amplitudes=(2.0, 3.0), total=None):
        components = ["A", "B"]
        result = []

        for index in range(2):
            result.append(SimpleNamespace(
                components=components,
                peak_position=np.full((1, 1), positions[index]),
                fwhm=np.full((1, 1), fwhms[index]),
                peak_amplitude=np.full((1, 1), amplitudes[index]),
                total_fitted_curves=None if total is None else total,
            ))

        return result

    def test_each_fitted_component_gives_a_curve(self):
        fit = _deconvolution_fit(None, self.maps(), 0, 0, X)

        assert len(fit["components"]) == 2 and fit["x"] is X
        assert fit["components"][0] == pytest.approx(gaussian_component(X, None, 3.0, 1.0, 2.0))
        assert fit["total"] is None and fit["baseline"] is None

    def test_a_component_with_non_finite_parameters_is_left_out(self):
        maps = self.maps(positions=(np.nan, 7.0))

        assert len(_deconvolution_fit(None, maps, 0, 0, X)["components"]) == 1

    def test_no_usable_component_means_no_fit(self):
        assert _deconvolution_fit(None, self.maps(amplitudes=(np.nan, np.inf)), 0, 0, X) is None

    def test_fewer_maps_than_components_stops_early(self):
        maps = self.maps()[:1]
        maps[0].components = ["A", "B"]

        assert len(_deconvolution_fit(None, maps, 0, 0, X)["components"]) == 1

    def test_a_stored_total_gives_the_baseline_by_subtraction(self):
        total = np.full((1, 1, X.size), 5.0)

        fit = _deconvolution_fit(None, self.maps(total=total), 0, 0, X)

        assert fit["total"].tolist() == [5.0] * X.size
        assert fit["baseline"] == pytest.approx(5.0 - np.sum(fit["components"], axis=0))

    @pytest.mark.parametrize("total", [np.full((1, 1, 5), 1.0), np.full((1, 1, 11), np.nan)])
    def test_a_stored_total_of_the_wrong_length_or_without_values_is_ignored(self, total):
        fit = _deconvolution_fit(None, self.maps(total=total), 0, 0, X)

        assert fit["total"] is None and fit["baseline"] is None


def single_map(status="valid", peak=5.0, fitted=None, baseline=1.0, slope=0.0, curvature=0.0, with_curves=True):
    fitted = np.full((1, 1, X.size), 3.0) if fitted is None else fitted

    return SimpleNamespace(
        fit_status=np.array([[status]], dtype=object),
        peak_position=np.array([[peak]]),
        baseline=np.array([[baseline]]),
        baseline_slope=np.array([[slope]]),
        baseline_curvature=np.array([[curvature]]),
        fitted_curves=fitted if with_curves else None,
    )


def dataset_with(fit_settings=None):
    return SimpleNamespace(fit_settings=fit_settings)


class TestSinglePeakFit:
    def test_a_valid_pixel_gives_total_baseline_and_component(self):
        fit = _single_peak_fit(dataset_with(), [single_map()], 0, 0, X)

        assert fit["baseline"].tolist() == [1.0] * X.size
        assert fit["components"][0].tolist() == [2.0] * X.size
        assert fit["total"].tolist() == [3.0] * X.size

    def test_the_baseline_follows_the_chosen_type(self):
        fit = _single_peak_fit(dataset_with({"baseline_type": "Linear"}), [single_map(baseline=1.0, slope=0.5)], 0, 0, X)

        assert fit["baseline"] == pytest.approx(1.0 + 0.5 * (X - 5.0))

    def test_non_finite_baseline_values_count_as_zero(self):
        fit = _single_peak_fit(dataset_with(), [single_map(baseline=np.nan)], 0, 0, X)

        assert fit["baseline"].tolist() == [0.0] * X.size

    def test_several_maps_share_the_first_baseline(self):
        maps = [single_map(baseline=1.0), single_map(baseline=2.0)]

        fit = _single_peak_fit(dataset_with(), maps, 0, 0, X)

        assert len(fit["components"]) == 2 and fit["baseline"].tolist() == [1.0] * X.size

    @pytest.mark.parametrize("fit_map", [
        single_map(status="no_peak"),
        single_map(with_curves=False),
        single_map(peak=np.nan),
        single_map(fitted=np.full((1, 1, 4), 3.0)),
    ])
    def test_unusable_maps_are_skipped(self, fit_map):
        assert _single_peak_fit(dataset_with(), [fit_map], 0, 0, X) is None


class TestFitProvider:
    def application_dataset(self, maps, fit_result_map=None):
        return SimpleNamespace(
            peak_result_maps=maps, fit_result_map=fit_result_map, fit_settings=None, is_calibrated=False,
            calibrated_dataset=None, spectral_dataset=SimpleNamespace(spectral_axis=X),
        )

    def test_a_single_peak_map_is_used_when_there_are_no_peak_maps(self):
        provider = make_fit_provider(self.application_dataset([], fit_result_map=single_map()))

        fit = provider(0, 0)

        assert fit["total"].tolist() == [3.0] * X.size

    def test_peak_maps_take_precedence(self):
        provider = make_fit_provider(self.application_dataset([single_map(), single_map()], fit_result_map=single_map(status="failed")))

        assert len(provider(0, 0)["components"]) == 2

    def test_deconvolution_maps_use_the_component_curves(self, monkeypatch):
        monkeypatch.setattr(two_d_deconvolution, "_component_curve", gaussian_component)
        fit_map = SimpleNamespace(
            components=["A"], peak_position=np.array([[5.0]]), fwhm=np.array([[1.0]]),
            peak_amplitude=np.array([[2.0]]), total_fitted_curves=None,
        )
        provider = make_fit_provider(self.application_dataset([fit_map]))

        assert len(provider(0, 0)["components"]) == 1

    def test_pixels_outside_the_map_and_broken_data_give_no_fit(self):
        provider = make_fit_provider(self.application_dataset([single_map()]))

        assert provider(5, 5) is None
        assert make_fit_provider(SimpleNamespace())(0, 0) is None


class TestNormalizationTerms:
    Y = np.array([1.0, -4.0, 2.0, np.nan])

    def test_no_normalization(self):
        assert _normalization_terms(self.Y, style(NORMALIZATIONS[0])) == (0.0, 1.0)

    def test_maximum_one_scales_by_the_largest_absolute_value(self):
        assert _normalization_terms(self.Y, style(NORMALIZATIONS[1])) == (0.0, 0.25)

    def test_min_max_shifts_and_scales_to_zero_one(self):
        assert _normalization_terms(self.Y, style(NORMALIZATIONS[2])) == (-4.0, 1.0 / 6.0)

    @pytest.mark.parametrize("normalization", [NORMALIZATIONS[1], NORMALIZATIONS[2]])
    @pytest.mark.parametrize("values", [np.zeros(4), np.full(4, 3.0) * 0, np.array([np.nan, np.nan])])
    def test_degenerate_data_is_left_unscaled(self, normalization, values):
        assert _normalization_terms(values, style(normalization)) == (0.0, 1.0)

    def test_a_constant_non_zero_signal_is_not_min_max_scaled(self):
        assert _normalization_terms(np.full(4, 3.0), style(NORMALIZATIONS[2])) == (0.0, 1.0)


class TestPreparedFits:
    def entries(self, count=3):
        return [SimpleNamespace(row=0, column=index, color="#336699") for index in range(count)]

    @staticmethod
    def spectra(row, column):
        return X[:3], np.array([0.0, 2.0, 4.0])

    @staticmethod
    def fits(row, column):
        return {"x": [0.0, 1.0, 2.0], "total": [1.0, 2.0, 3.0], "baseline": [1.0, 1.0, 1.0], "components": [[0.0, 1.0, 2.0], None]}

    def test_fits_follow_the_normalisation_and_stack_offset_of_their_spectra(self):
        result = prepared_fits(self.entries(2), self.spectra, self.fits, style(NORMALIZATIONS[1], offset=0.5))

        entry, x, total, baseline, components = result[1]

        assert entry.column == 1 and x.tolist() == [0.0, 1.0, 2.0]
        assert total.tolist() == pytest.approx([0.25 + 0.5, 0.5 + 0.5, 0.75 + 0.5])
        assert baseline.tolist() == pytest.approx([0.25 + 0.5] * 3)
        assert len(components) == 1 and components[0].tolist() == pytest.approx([0.0, 0.25, 0.5])

    def test_the_first_fit_is_not_lifted(self):
        entry, x, total, baseline, components = prepared_fits(self.entries(1), self.spectra, self.fits, style(offset=1.0))[0]

        assert total.tolist() == [1.0, 2.0, 3.0] and baseline.tolist() == [1.0, 1.0, 1.0]

    def test_pixels_without_a_fit_are_skipped_but_still_take_their_place_in_the_stack(self):
        def partial(row, column):
            return None if column == 1 else self.fits(row, column)

        result = prepared_fits(self.entries(3), self.spectra, partial, style(offset=0.5))

        assert [item[0].column for item in result] == [0, 2]
        assert result[1][2].tolist() == [1.0 + 4.0, 2.0 + 4.0, 3.0 + 4.0]

    def test_a_fit_without_baseline_or_total_gets_a_flat_baseline_at_its_lift(self):
        def bare(row, column):
            return {"x": [0.0, 1.0], "total": None, "baseline": None, "components": None}

        entry, x, total, baseline, components = prepared_fits(self.entries(2), self.spectra, bare, style(offset=0.5))[1]

        assert total is None and baseline.tolist() == [2.0, 2.0] and components == []

    def test_no_entries_give_no_fits(self):
        assert prepared_fits([], self.spectra, self.fits, style()) == []


@pytest.fixture
def axes():
    figure, axis = plt.subplots()
    yield axis
    plt.close(figure)


def one_fit(components=1):
    entry = SimpleNamespace(row=0, column=0, color="#336699")
    x = np.array([0.0, 1.0, 2.0])
    curves = [np.array([0.0, 1.0, 0.0]) + index for index in range(components)]

    return [(entry, x, np.array([1.0, 2.0, 1.0]), np.array([1.0, 1.0, 1.0]), curves)]


class TestDrawOverlayFits:
    def test_the_original_view_draws_nothing(self, axes):
        draw_overlay_fits(axes, one_fit(), style(), FillSettings(mode="Both", view=VIEW_ORIGINAL))

        assert len(axes.lines) == 0 and len(axes.collections) == 0

    def test_the_fit_view_draws_the_total_in_a_darker_shade_of_the_entry_colour(self, axes):
        draw_overlay_fits(axes, one_fit(), style(line_width=2.0), FillSettings(view=VIEW_FIT))

        (line,) = axes.lines

        assert line.get_color() == pytest.approx(_mix("#336699", "black", 0.45))
        assert line.get_linewidth() == 2.0 and line.get_linestyle() == "-" and line.get_zorder() == 3

    def test_thin_lines_are_widened_to_a_minimum(self, axes):
        draw_overlay_fits(axes, one_fit(), style(line_width=0.1), FillSettings(view=VIEW_FIT))

        assert axes.lines[0].get_linewidth() == 0.8

    def test_the_components_view_adds_dashed_component_curves_on_the_baseline(self, axes):
        draw_overlay_fits(axes, one_fit(components=2), style(line_width=2.0), FillSettings(view=VIEW_COMPONENTS))

        total, first, second = axes.lines

        assert first.get_linestyle() == "--" and first.get_zorder() == 2.5
        assert first.get_linewidth() == pytest.approx(1.6)
        assert first.get_ydata().tolist() == [1.0, 2.0, 1.0] and second.get_ydata().tolist() == [2.0, 3.0, 2.0]
        assert first.get_color() == pytest.approx(_mix("#336699", "white", 0.30))
        assert second.get_color() == pytest.approx(_mix("#336699", "white", 0.50))

    def test_component_shades_repeat_after_three(self, axes):
        draw_overlay_fits(axes, one_fit(components=4), style(), FillSettings(view=VIEW_COMPONENTS))

        assert axes.lines[1].get_color() == pytest.approx(axes.lines[4].get_color())

    def test_a_fit_without_a_total_is_drawn_without_its_total_line(self, axes):
        entry, x, total, baseline, components = one_fit()[0]

        draw_overlay_fits(axes, [(entry, x, None, baseline, components)], style(), FillSettings(view=VIEW_FIT))

        assert len(axes.lines) == 0

    def test_the_fill_setting_shades_the_fit(self, axes):
        draw_overlay_fits(axes, one_fit(), style(), FillSettings(mode="Total fit", view=VIEW_FIT))

        assert len(axes.collections) == 1
