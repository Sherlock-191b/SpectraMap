# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Statistical peak-evidence test: is there a real peak in this ROI?"""

import numpy as np
import pytest
from scipy.stats import gumbel_r

from spectramap.analysis.peak_evidence import (
    MIN_POINTS,
    PeakEvidenceTester,
    _polynomial_basis,
    _template_bank,
    _template_values,
    baseline_degree_from_name,
    benjamini_hochberg,
    evaluate_map_evidence,
    get_tester,
    roi_mask,
)

N = 100
X = np.arange(float(N))


def bump(centre=50.0, width=10.0, height=5.0):
    return height * np.exp(-4.0 * np.log(2.0) * ((X - centre) / width) ** 2)


@pytest.fixture(scope="module")
def tester():
    return PeakEvidenceTester(N, 0, n_simulations=500)


@pytest.fixture
def noise(rng):
    return rng.normal(0.0, 1.0, N)


class TestBaselineDegree:
    @pytest.mark.parametrize("name, degree", [
        ("None", 0), ("Constant", 0), ("Linear", 1), ("Quadratic", 2),
        ("Polynomial degree 2", 2), ("  linear ", 1),
    ])
    def test_known_names(self, name, degree):
        assert baseline_degree_from_name(name) == degree

    def test_unknown_names_fall_back_to_zero(self):
        assert baseline_degree_from_name("Cubic") == 0


class TestBuildingBlocks:
    @pytest.mark.parametrize("degree", [0, 1, 2])
    def test_polynomial_basis_is_orthonormal_and_contains_the_constant(self, degree):
        basis = _polynomial_basis(50, degree)

        assert basis.shape == (50, degree + 1)
        assert basis.T @ basis == pytest.approx(np.eye(degree + 1), abs=1e-12)
        ones = np.ones(50)
        assert basis @ (basis.T @ ones) == pytest.approx(ones)

    @pytest.mark.parametrize("shape", [0, 1])
    def test_template_is_one_at_the_centre_and_half_at_half_the_width(self, shape):
        values = _template_values(101, 50.0, 20.0, shape)

        assert values[50] == pytest.approx(1.0)
        assert values[60] == pytest.approx(0.5)
        assert values[40] == pytest.approx(0.5)

    def test_template_bank_has_both_shapes_for_every_position(self):
        templates, description = _template_bank(60)

        assert templates.shape == (60, len(description))
        shapes = description[:, 2]
        assert set(shapes) == {0.0, 1.0}
        assert np.sum(shapes == 0.0) == np.sum(shapes == 1.0)

    def test_template_centres_stay_inside_the_roi(self):
        _, description = _template_bank(60)
        centres, widths = description[:, 0], description[:, 1]

        assert np.all(centres >= widths / 2.0 - 1e-9)
        assert np.all(centres <= 59 - widths / 2.0 + 1e-9)
        assert widths.max() <= 30.0 + 1e-9 and widths.min() >= 2.5

    def test_a_tiny_roi_has_no_templates(self):
        with pytest.raises(ValueError, match="ROI too small"):
            _template_bank(4)


class TestTesterSetup:
    def test_minimum_number_of_points(self):
        with pytest.raises(ValueError, match=str(MIN_POINTS)):
            PeakEvidenceTester(MIN_POINTS - 1, 0, n_simulations=50)

    def test_the_smallest_allowed_roi_works(self):
        small = PeakEvidenceTester(MIN_POINTS, 0, n_simulations=100)

        assert small.templates.shape[0] == MIN_POINTS

    @pytest.mark.parametrize("degree", [0, 1, 2])
    def test_degrees_of_freedom_and_baseline_free_templates(self, degree):
        tester_ = PeakEvidenceTester(60, degree, n_simulations=100)

        assert tester_.dof == 60 - degree - 2
        assert np.abs(tester_.basis.T @ tester_.templates).max() < 1e-9
        assert tester_.templates.shape[1] == len(tester_.description) == len(tester_.norms)

    def test_the_null_distribution_is_fitted(self, tester):
        assert np.isfinite(tester.null_loc) and tester.null_scale > 0.0

    def test_same_seed_same_null(self):
        first = PeakEvidenceTester(50, 0, n_simulations=200, seed=7)
        second = PeakEvidenceTester(50, 0, n_simulations=200, seed=7)

        assert (first.null_loc, first.null_scale) == (second.null_loc, second.null_scale)

    def test_testers_are_cached_per_size_and_degree(self):
        assert get_tester(40, 0) is get_tester(40, 0)
        assert get_tester(40, 0) is not get_tester(40, 1)
        assert get_tester(40, 0) is not get_tester(41, 0)


class TestDetectingPeaks:
    def test_a_clear_peak_is_found_where_it_is(self, tester, noise):
        t, p, flanks, index = tester.test(bump() + noise)

        assert p[0] < 1e-6 and flanks[0]
        centre, width, _ = tester.description[index[0]]
        assert centre == pytest.approx(50.0, abs=2.0)
        assert width == pytest.approx(10.0, rel=0.4)

    def test_lorentzian_shaped_peaks_are_found_too(self, tester, noise):
        lorentzian = 5.0 / (1.0 + 4.0 * ((X - 30.0) / 8.0) ** 2)

        _, p, flanks, _ = tester.test(lorentzian + noise)

        assert p[0] < 1e-6 and flanks[0]

    def test_pure_noise_is_not_a_peak(self, rng, tester):
        spectra = rng.normal(0, 1, (400, N))

        _, p, _, _ = tester.test(spectra)

        assert np.mean(p < 0.05) < 0.08

    def test_the_raw_p_values_are_never_too_optimistic(self, rng):
        reference = PeakEvidenceTester(N, 0, n_simulations=1500)
        spectra = rng.normal(0, 1, (600, N))

        best, _, _ = reference._best_template(spectra)
        p = gumbel_r.sf(best, loc=reference.null_loc, scale=reference.null_scale)

        assert 0.02 < np.mean(p < 0.05) < 0.08
        assert np.mean(p < 0.01) < 0.02

    def test_a_flat_spectrum_has_no_evidence(self, tester):
        _, p, flanks, _ = tester.test(np.full(N, 3.0))

        assert p[0] == 1.0 and not flanks[0]

    def test_a_single_spectrum_or_a_block_gives_one_result_per_spectrum(self, tester, noise):
        assert tester.test(noise)[1].shape == (1,)
        assert tester.test(np.vstack([noise, noise, noise]))[1].shape == (3,)

    def test_offset_and_scale_do_not_matter(self, tester, noise):
        y = bump() + noise

        base = tester.test(y)[0]

        assert tester.test(y + 1000.0)[0] == pytest.approx(base)
        assert tester.test(y * 1e6)[0] == pytest.approx(base)

    def test_a_weaker_peak_has_less_evidence(self, tester, noise):
        strong = tester.test(bump(height=6.0) + noise)[0][0]
        weak = tester.test(bump(height=2.0) + noise)[0][0]

        assert strong > weak


class TestShapesThatAreNotPeaks:
    @pytest.mark.parametrize("name", ["ramp", "step", "bowl", "decay"])
    def test_the_flank_check_rejects_them_even_when_a_template_fits(self, tester, rng, name):
        signals = {
            "ramp": np.linspace(0, 10, N),
            "step": (X > 50) * 5.0,
            "bowl": ((X - 50) / 25.0) ** 2 * 5.0,
            "decay": 10.0 * np.exp(-X / 15.0),
        }

        t, p, flanks, _ = tester.test(signals[name] + rng.normal(0, 1, N))

        assert p[0] == 1.0 and not flanks[0]

    def test_a_straight_background_needs_a_linear_baseline(self, rng):
        line = 0.1 * X + rng.normal(0, 1, N)
        linear = PeakEvidenceTester(N, 1, n_simulations=500)

        assert linear.test(line)[1][0] == 1.0
        assert linear.test(line + bump())[1][0] < 1e-6

    def test_a_curved_background_needs_a_quadratic_baseline(self, rng):
        parabola = 0.002 * (X - 50.0) ** 2 + rng.normal(0, 1, N)
        quadratic = PeakEvidenceTester(N, 2, n_simulations=500)

        assert quadratic.test(parabola)[1][0] == 1.0
        assert quadratic.test(parabola + bump(30.0, 8.0, 6.0))[1][0] < 1e-6

    def test_the_flank_threshold_is_adjustable(self, rng):
        y = bump() + rng.normal(0, 1, N)
        default = PeakEvidenceTester(N, 0, n_simulations=300)
        strict = PeakEvidenceTester(N, 0, n_simulations=300, flank_z=100.0)

        assert default.flank_z == 1.0 and strict.flank_z == 100.0
        assert default.test(y)[1][0] < 1e-6
        assert strict.test(y)[1][0] == 1.0


class TestDirections:
    @pytest.fixture
    def dip(self, noise):
        return -bump() + noise

    def test_positive_only_ignores_dips(self, tester, dip):
        _, p, _, _, sign = tester.test_direction(dip, "Positive only")

        assert p[0] > 1e-3 and sign[0] == 1

    def test_negative_only_finds_dips(self, tester, dip):
        _, p, _, _, sign = tester.test_direction(dip, "Negative only")

        assert p[0] < 1e-6 and sign[0] == -1

    def test_both_directions_double_the_p_value(self, tester, dip, noise):
        _, p_single, *_ = tester.test_direction(dip, "Negative only")
        _, p_both, _, _, sign = tester.test_direction(dip, "Positive and negative")

        assert sign[0] == -1
        assert p_both[0] == pytest.approx(2.0 * p_single[0])

    def test_both_directions_pick_the_peak_when_there_is_one(self, tester, noise):
        _, p, _, _, sign = tester.test_direction(bump() + noise, "Positive and negative")

        assert sign[0] == 1 and p[0] < 1e-6

    def test_both_directions_p_value_is_capped_at_one(self, tester, noise):
        flat = np.full(N, 1.0)

        assert tester.test_direction(flat, "Positive and negative")[1][0] == 1.0

    def test_one_sign_per_spectrum(self, tester, noise):
        block = np.vstack([bump() + noise, -bump() + noise])

        sign = tester.test_direction(block, "Positive and negative")[4]

        assert sign.tolist() == [1, -1]


class TestBenjaminiHochberg:
    def test_textbook_example(self):
        q = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])

        assert q == pytest.approx([0.02, 0.04, 0.04, 0.02])

    def test_q_values_are_never_below_p_and_never_above_one(self, rng):
        p = rng.uniform(size=200)

        q = benjamini_hochberg(p)

        assert np.all(q >= p - 1e-12) and np.all(q <= 1.0)

    def test_order_of_p_values_is_preserved(self, rng):
        p = rng.uniform(size=100)
        q = benjamini_hochberg(p)

        assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)

    def test_nan_stays_nan_and_is_not_counted(self):
        q = benjamini_hochberg([0.01, np.nan, 0.5])

        assert np.isnan(q[1])
        assert q[0] == pytest.approx(0.02) and q[2] == pytest.approx(0.5)

    def test_only_nan(self):
        assert np.all(np.isnan(benjamini_hochberg([np.nan, np.nan])))

    def test_keeps_the_input_shape(self):
        assert benjamini_hochberg(np.full((3, 4), 0.5)).shape == (3, 4)


class TestRoiMask:
    AXIS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    def test_no_bounds_keeps_everything(self):
        assert roi_mask(self.AXIS).all()
        assert roi_mask(self.AXIS, 2.0, None).all()

    def test_bounds_are_inclusive(self):
        assert roi_mask(self.AXIS, 2.0, 4.0).tolist() == [False, True, True, True, False]

    def test_reversed_bounds(self):
        assert roi_mask(self.AXIS, 4.0, 2.0).tolist() == [False, True, True, True, False]


class TestMapEvidence:
    POINTS = 80
    AXIS = np.linspace(400.0, 800.0, POINTS)

    def spectrum(self, rng, centre=600.0, height=8.0, noise=1.0, sign=1.0):
        peak = height * np.exp(-4 * np.log(2) * ((self.AXIS - centre) / 40.0) ** 2)
        return sign * peak + rng.normal(0, noise, self.POINTS)

    @pytest.fixture
    def cube(self, rng):
        cube = np.stack([
            np.stack([self.spectrum(rng, height=0.0) for _ in range(4)]) for _ in range(3)
        ])
        cube[0, 0] = self.spectrum(rng)
        cube[1, 1] = self.spectrum(rng)
        cube[2, 3] = self.spectrum(rng, sign=-1.0)
        return cube

    def test_peak_pixels_stand_out_and_noise_pixels_do_not(self, cube):
        result = evaluate_map_evidence(cube, spectral_axis=self.AXIS)

        assert result["p_value"][0, 0] < 1e-6 and result["p_value"][1, 1] < 1e-6
        assert result["q_value"][0, 0] < 0.001
        quiet = np.ones(cube.shape[:2], bool)
        quiet[[0, 1, 2], [0, 1, 3]] = False
        assert np.median(result["p_value"][quiet]) > 0.5
        assert (result["q_value"][quiet] > 0.05).mean() > 0.8

    def test_all_outputs_have_the_map_shape(self, cube):
        result = evaluate_map_evidence(cube, spectral_axis=self.AXIS)

        assert set(result) == {"t_score", "p_value", "q_value", "reason", "peak_sign"}
        assert all(array.shape == (3, 4) for array in result.values())
        assert (result["reason"] == "").all()
        assert (result["peak_sign"] == 1).all()

    def test_dips_need_a_direction_that_allows_them(self, cube):
        positive = evaluate_map_evidence(cube, spectral_axis=self.AXIS)
        both = evaluate_map_evidence(cube, spectral_axis=self.AXIS, peak_direction="Positive and negative")

        assert positive["p_value"][2, 3] > 1e-3
        assert both["p_value"][2, 3] < 1e-6 and both["peak_sign"][2, 3] == -1
        assert both["peak_sign"][0, 0] == 1

    def test_excluded_pixels_get_a_reason_and_no_numbers(self, cube):
        valid = np.ones(cube.shape[:2], bool)
        valid[0, 0] = False

        result = evaluate_map_evidence(cube, spectral_axis=self.AXIS, valid_mask=valid)

        assert result["reason"][0, 0] == "Pixel excluded before testing."
        assert np.isnan(result["t_score"][0, 0]) and np.isnan(result["p_value"][0, 0])
        assert np.isnan(result["q_value"][0, 0]) and result["peak_sign"][0, 0] == 0

    def test_constant_and_invalid_spectra_are_explained(self, cube):
        cube = cube.copy()
        cube[0, 1] = 5.0
        cube[0, 2, 10] = np.nan

        result = evaluate_map_evidence(cube, spectral_axis=self.AXIS)

        assert result["reason"][0, 1] == result["reason"][0, 2] == "Spectrum is constant or contains invalid values."
        assert np.isnan(result["p_value"][0, 1]) and np.isnan(result["p_value"][0, 2])

    def test_a_roi_with_too_few_points(self, cube):
        result = evaluate_map_evidence(cube, spectral_axis=self.AXIS, roi_minimum=600.0, roi_maximum=640.0)

        assert (result["reason"] == "Too few points in the ROI for a peak test.").all()
        assert np.isnan(result["p_value"]).all()

    def test_a_peak_outside_the_roi_is_not_seen(self, cube):
        result = evaluate_map_evidence(cube, spectral_axis=self.AXIS, roi_minimum=700.0, roi_maximum=800.0)

        assert result["p_value"][0, 0] > 0.01

    def test_a_roi_around_the_peak_still_finds_it(self, cube):
        result = evaluate_map_evidence(cube, spectral_axis=self.AXIS, roi_minimum=500.0, roi_maximum=700.0)

        assert result["p_value"][0, 0] < 1e-4

    def test_a_descending_axis_gives_the_same_answer(self, cube):
        forward = evaluate_map_evidence(cube, spectral_axis=self.AXIS)
        backward = evaluate_map_evidence(cube[..., ::-1], spectral_axis=self.AXIS[::-1])

        assert backward["t_score"] == pytest.approx(forward["t_score"])

    def test_the_baseline_type_is_used(self, rng):
        slope = np.linspace(0, 6, self.POINTS)
        cube = np.stack([[slope + rng.normal(0, 1, self.POINTS) for _ in range(2)]])

        constant = evaluate_map_evidence(cube, spectral_axis=self.AXIS, baseline_type="Constant")
        linear = evaluate_map_evidence(cube, spectral_axis=self.AXIS, baseline_type="Linear")

        assert (constant["p_value"] == 1.0).all()
        assert (linear["p_value"] > 0.05).all()
        assert linear["t_score"].max() < constant["t_score"].min()

    def test_per_pixel_calibrated_axes_and_mixed_roi_sizes(self, rng):
        offsets = np.array([[0.0, 30.0], [60.0, 90.0]])
        axes = self.AXIS[None, None, :] + offsets[:, :, None]
        cube = np.zeros((2, 2, self.POINTS))
        for row in range(2):
            for column in range(2):
                centre = 600.0 + offsets[row, column]
                cube[row, column] = self.spectrum_on(axes[row, column], rng, centre)

        result = evaluate_map_evidence(
            cube, calibrated_axes=axes, roi_minimum=480.0, roi_maximum=720.0)

        assert np.all(np.isfinite(result["p_value"]))
        assert (result["p_value"] < 1e-4).sum() >= 2

    @staticmethod
    def spectrum_on(axis, rng, centre):
        return 8.0 * np.exp(-4 * np.log(2) * ((axis - centre) / 40.0) ** 2) + rng.normal(0, 1, axis.size)

    def test_progress_is_reported_up_to_the_number_of_tested_pixels(self, cube):
        calls = []

        evaluate_map_evidence(cube, spectral_axis=self.AXIS, progress_callback=lambda d, t: calls.append((d, t)))

        assert calls[-1] == (12, 12)
        assert [d for d, _ in calls] == sorted(d for d, _ in calls)

    def test_progress_counts_only_testable_pixels(self, cube):
        valid = np.ones(cube.shape[:2], bool)
        valid[:, 0] = False
        calls = []

        evaluate_map_evidence(
            cube, spectral_axis=self.AXIS, valid_mask=valid, progress_callback=lambda d, t: calls.append((d, t)))

        assert calls[-1] == (9, 9)
