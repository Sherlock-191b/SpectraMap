# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Deconvolution building blocks: components, result map and line shapes.

(The fitting and storage functions of two_d_deconvolution.py are covered in later files.)
"""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.analysis.fitting_models import DEFAULT_MIXING, peak_area
from spectramap.analysis.two_d_deconvolution import (
    SUPPORTED_MODELS,
    DeconvolutionComponent,
    DeconvolutionResultMap,
    RepresentativeFitResult,
    _component_area,
    _component_curve,
    _gaussian,
    _lorentzian,
    _pseudo_voigt,
    evaluate_pixel_components,
)

X = np.linspace(-50.0, 50.0, 2001)


class TestDeconvolutionComponent:
    def test_defaults(self):
        component = DeconvolutionComponent()

        assert (component.name, component.model) == ("Peak 1", "Lorentzian")
        assert (component.center, component.fwhm, component.amplitude) == (0.0, 1.0, 1.0)
        assert not (component.fixed_center or component.fixed_fwhm or component.fixed_amplitude)
        assert component.mixing == DEFAULT_MIXING and not component.fixed_mixing
        assert None is component.lower_center is component.upper_fwhm is component.lower_mixing

    def test_positional_construction_keeps_working(self):
        component = DeconvolutionComponent("A", "Gaussian", 10.0, 2.0, 5.0)

        assert (component.name, component.model, component.center, component.fwhm, component.amplitude) == (
            "A", "Gaussian", 10.0, 2.0, 5.0)

    def test_the_supported_models(self):
        assert SUPPORTED_MODELS == ("Gaussian", "Lorentzian", "Pseudo-Voigt")


class TestRepresentativeFitResult:
    def test_optional_fields(self):
        empty = np.zeros(3)

        result = RepresentativeFitResult(empty, empty, empty, empty, empty, {}, [], 0.9, True)

        assert result.message == "" and result.component_errors is None and result.success


class TestResultMap:
    @pytest.fixture
    def result_map(self):
        return DeconvolutionResultMap((2, 3), 50)

    def test_arrays_start_empty(self, result_map):
        for name in ("peak_position", "peak_amplitude", "peak_intensity", "fwhm", "peak_area",
                     "fit_residual", "r_squared", "baseline", "baseline_slope", "mixing", "mixing_error",
                     "detection_p_value", "peak_position_error", "peak_polarity"):
            array = getattr(result_map, name)
            assert array.shape == (2, 3) and array.dtype == float and np.isnan(array).all(), name
        assert (result_map.fit_status == "not_processed").all()
        assert (result_map.error_message == "").all() and (result_map.fit_source == "deconvolution").all()

    def test_the_baseline_curvature_starts_at_zero(self, result_map):
        assert (result_map.baseline_curvature == 0.0).all()

    def test_bookkeeping_defaults(self, result_map):
        assert result_map.n_points == 50 and result_map.shape == (2, 3)
        assert result_map.components == [] and result_map.component_labels == []
        assert result_map.baseline_mode == "Constant"
        assert result_map.roi_minimum is None and result_map.roi_maximum is None
        assert (result_map.screened_pixel_count, result_map.skipped_pixel_count) == (0, 0)
        assert result_map.is_quick_validation is False and result_map.validation_row_limit is None
        assert result_map.validation_total_rows == 2
        assert result_map.fitted_curves is None and result_map.total_fitted_curves is None

    def test_the_total_curve_array_can_be_shared(self):
        shared = np.zeros((2, 3, 50), dtype=np.float32)

        first = DeconvolutionResultMap((2, 3), 50, shared)
        second = DeconvolutionResultMap((2, 3), 50, shared)

        assert first.total_fitted_curves is second.total_fitted_curves is shared

    def test_properties_are_returned_as_float_arrays(self, result_map):
        result_map.fwhm[0, 0] = 4.0

        values = result_map.get_property("fwhm")

        assert values.dtype == float and values[0, 0] == 4.0

    def test_unknown_properties_are_refused(self, result_map):
        with pytest.raises(ValueError, match="Unknown deconvolution property"):
            result_map.get_property("baseline")

    def test_a_missing_array_is_reported(self, result_map):
        result_map.mixing_error = None

        with pytest.raises(KeyError, match="not available"):
            result_map.get_property("mixing_error")

    def test_every_listed_property_is_available(self, result_map):
        for name in DeconvolutionResultMap.PROPERTY_NAMES:
            assert result_map.get_property(name).shape == (2, 3)


class TestLineShapes:
    @pytest.mark.parametrize("shape", [_gaussian, _lorentzian])
    def test_height_and_half_width(self, shape):
        assert shape(np.array([10.0]), 10.0, 6.0, 7.0)[0] == pytest.approx(7.0)
        assert shape(np.array([13.0, 7.0]), 10.0, 6.0, 7.0) == pytest.approx([3.5, 3.5])

    @pytest.mark.parametrize("shape", [_gaussian, _lorentzian])
    def test_negative_amplitudes_make_dips(self, shape):
        assert shape(np.array([0.0]), 0.0, 2.0, -3.0)[0] == pytest.approx(-3.0)

    @pytest.mark.parametrize("shape", [_gaussian, _lorentzian])
    def test_a_zero_or_negative_width_does_not_produce_nan(self, shape):
        values = shape(np.array([-1.0, 0.0, 1.0]), 0.0, 0.0, 5.0)

        assert np.isfinite(values).all() and values[1] == pytest.approx(5.0)
        assert np.isfinite(shape(np.array([0.0, 1.0]), 0.0, -2.0, 5.0)).all()

    def test_the_lorentzian_has_heavier_tails(self):
        far = np.array([20.0])

        assert _lorentzian(far, 0.0, 4.0, 1.0)[0] > _gaussian(far, 0.0, 4.0, 1.0)[0]

    def test_pseudo_voigt_blends_the_two_shapes(self):
        gaussian = _gaussian(X, 0.0, 6.0, 2.0)
        lorentzian = _lorentzian(X, 0.0, 6.0, 2.0)

        assert _pseudo_voigt(X, 0.0, 6.0, 2.0, 0.0) == pytest.approx(gaussian)
        assert _pseudo_voigt(X, 0.0, 6.0, 2.0, 1.0) == pytest.approx(lorentzian)
        assert _pseudo_voigt(X, 0.0, 6.0, 2.0, 0.25) == pytest.approx(0.75 * gaussian + 0.25 * lorentzian)
        assert _pseudo_voigt(X, 0.0, 6.0, 2.0) == pytest.approx(0.5 * gaussian + 0.5 * lorentzian)

    @pytest.mark.parametrize("mixing, expected", [(-3.0, 0.0), (7.0, 1.0)])
    def test_pseudo_voigt_mixing_is_limited_to_zero_one(self, mixing, expected):
        assert _pseudo_voigt(X, 0.0, 6.0, 2.0, mixing) == pytest.approx(_pseudo_voigt(X, 0.0, 6.0, 2.0, expected))


class TestComponentCurveAndArea:
    @pytest.mark.parametrize("model, shape", [("Gaussian", _gaussian), ("Lorentzian", _lorentzian)])
    def test_the_model_selects_the_shape(self, model, shape):
        component = DeconvolutionComponent(model=model)

        assert _component_curve(X, component, 5.0, 6.0, 2.0) == pytest.approx(shape(X, 5.0, 6.0, 2.0))

    def test_an_unknown_model_is_treated_as_lorentzian(self):
        component = DeconvolutionComponent(model="Mystery")

        assert _component_curve(X, component, 5.0, 6.0, 2.0) == pytest.approx(_lorentzian(X, 5.0, 6.0, 2.0))

    def test_pseudo_voigt_uses_the_component_mixing_unless_overridden(self):
        component = DeconvolutionComponent(model="Pseudo-Voigt", mixing=0.2)

        assert _component_curve(X, component, 0.0, 6.0, 2.0) == pytest.approx(_pseudo_voigt(X, 0.0, 6.0, 2.0, 0.2))
        assert _component_curve(X, component, 0.0, 6.0, 2.0, 0.9) == pytest.approx(_pseudo_voigt(X, 0.0, 6.0, 2.0, 0.9))

    @pytest.mark.parametrize("model, mixing", [("Gaussian", None), ("Lorentzian", None), ("Pseudo-Voigt", 0.3)])
    def test_the_analytic_area_matches_numerical_integration(self, model, mixing):
        wide = np.linspace(-2000.0, 2000.0, 400001)
        component = DeconvolutionComponent(model=model, mixing=0.3)
        curve = _component_curve(wide, component, 0.0, 4.0, 3.0)

        assert _component_area(component, 0.0, 4.0, 3.0, mixing) == pytest.approx(float(np.sum((curve[1:] + curve[:-1]) * np.diff(wide)) / 2.0), rel=0.01)

    def test_area_follows_the_shared_formula_and_ignores_the_sign_of_the_width(self):
        component = DeconvolutionComponent(model="Pseudo-Voigt", mixing=0.4)

        assert _component_area(component, 0.0, -4.0, 3.0) == pytest.approx(peak_area("Pseudo-Voigt", 3.0, 4.0, 0.4))
        assert _component_area(component, 0.0, 4.0, 3.0, 0.9) == pytest.approx(peak_area("Pseudo-Voigt", 3.0, 4.0, 0.9))

    def test_a_dip_has_a_negative_area(self):
        assert _component_area(DeconvolutionComponent(model="Gaussian"), 0.0, 4.0, -3.0) < 0.0

    def test_a_zero_width_gives_a_tiny_but_finite_area(self):
        assert np.isfinite(_component_area(DeconvolutionComponent(model="Gaussian"), 0.0, 0.0, 3.0))


class TestEvaluatePixelComponents:
    def build(self, models=("Gaussian", "Pseudo-Voigt")):
        components = [DeconvolutionComponent(name=f"P{i + 1}", model=model, mixing=0.5) for i, model in enumerate(models)]
        maps = []
        for index in range(len(components)):
            result_map = DeconvolutionResultMap((1, 2), 10)
            result_map.components = components
            result_map.peak_position[0] = [10.0 + 20 * index, 11.0 + 20 * index]
            result_map.fwhm[0] = [4.0, 5.0]
            result_map.peak_amplitude[0] = [3.0, 6.0]
            maps.append(result_map)
        return components, maps

    def test_one_curve_per_component_from_the_stored_values(self):
        components, maps = self.build()
        x = np.linspace(0.0, 50.0, 501)

        curves = evaluate_pixel_components(maps, 0, 1, x)

        assert [name for name, _ in curves] == ["P1", "P2"]
        assert curves[0][1] == pytest.approx(_gaussian(x, 11.0, 5.0, 6.0))
        assert curves[1][1] == pytest.approx(_pseudo_voigt(x, 31.0, 5.0, 6.0, 0.5))

    def test_the_stored_mixing_overrides_the_component_default(self):
        components, maps = self.build()
        maps[1].mixing[0, 1] = 0.9
        x = np.linspace(0.0, 50.0, 501)

        curves = evaluate_pixel_components(maps, 0, 1, x)

        assert curves[1][1] == pytest.approx(_pseudo_voigt(x, 31.0, 5.0, 6.0, 0.9))

    def test_a_pixel_without_a_fit_gives_no_curve(self):
        components, maps = self.build()
        maps[0].peak_position[0, 0] = np.nan

        curves = evaluate_pixel_components(maps, 0, 0, np.linspace(0, 50, 11))

        assert curves[0] == ("P1", None) and curves[1][1] is not None

    @pytest.mark.parametrize("field", ["fwhm", "peak_amplitude"])
    def test_any_missing_value_gives_no_curve(self, field):
        components, maps = self.build()
        getattr(maps[1], field)[0, 0] = np.nan

        assert evaluate_pixel_components(maps, 0, 0, np.linspace(0, 50, 11))[1][1] is None

    def test_extra_maps_beyond_the_components_are_ignored(self):
        components, maps = self.build()

        assert len(evaluate_pixel_components(maps + [maps[0]], 0, 0, np.linspace(0, 50, 11))) == 2

    def test_maps_without_components_give_nothing(self):
        assert evaluate_pixel_components([DeconvolutionResultMap((1, 1), 5)], 0, 0, [0.0, 1.0]) == []
        assert evaluate_pixel_components([], 0, 0, [0.0, 1.0]) == []

    def test_a_map_without_a_mixing_array_is_tolerated(self):
        components, maps = self.build()
        maps[1].mixing = None

        assert evaluate_pixel_components(maps, 0, 0, np.linspace(0, 50, 11))[1][1] is not None
