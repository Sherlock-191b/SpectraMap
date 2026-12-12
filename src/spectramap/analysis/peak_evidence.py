# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Statistical test for "is there a real peak in this ROI?".

Unit-free: works in sample-index space, so it does not care about nm, cm^-1,
eV or detector counts. It answers one question per spectrum:

    Does a localized bump (Gaussian or Lorentzian shape, any plausible width,
    centre inside the ROI, allowed direction) explain the data significantly
    better than the chosen baseline alone, AND does the data fall away on
    BOTH sides of that bump?

How it works
------------
1. The polynomial baseline (degree 0, 1 or 2) is projected out analytically.
2. A bank of peak templates (two shapes, many widths and centres) is matched
   against the residual. The largest amplitude t-statistic wins.
3. The null distribution of that maximum is simulated once per ROI size with
   white noise and described by a Gumbel tail, so the p-value already
   accounts for searching over many widths and centres.
4. A two-flank check requires the data next to the peak top to be lower on
   both sides (after removing only a constant or a straight line). This
   rejects growing, decaying, step-like and bowl-shaped signals.
5. Benjamini-Hochberg turns per-pixel p-values into q-values, which control
   the false-discovery rate over the whole map.

Dips are handled by testing the sign-flipped spectrum. When both directions
are allowed, the better of the two tests is used and its p-value is doubled
to account for testing twice.

The noise is assumed to be roughly white. Strongly correlated noise (slow
drifts) makes the test more permissive.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.stats import gumbel_r

from .fitting_models import (
    direction_signs,
    normalize_baseline_name,
)

BASELINE_DEGREES = {
    "None": 0,
    "Constant": 0,
    "Linear": 1,
    "Polynomial degree 2": 2,
}

MIN_POINTS = 12
DEFAULT_FLANK_Z = 1.0


def baseline_degree_from_name(name) -> int:
    """Return the polynomial degree for a baseline name (0 if unknown)."""
    try:
        canonical = normalize_baseline_name(name)

    except ValueError:
        return 0

    return BASELINE_DEGREES.get(canonical, 0)


def _polynomial_basis(n_points: int, degree: int) -> np.ndarray:
    """Orthonormal polynomial basis, shape (n_points, degree + 1)."""
    grid = np.linspace(-1.0, 1.0, n_points)
    basis, _ = np.linalg.qr(np.vander(grid, degree + 1, increasing=True))
    return basis


def _template_values(n_points, centre, width, shape):
    offset = (np.arange(n_points, dtype=float) - centre) / width

    if shape == 0:
        return np.exp(-4.0 * np.log(2.0) * offset ** 2)

    return 1.0 / (1.0 + 4.0 * offset ** 2)


def _template_bank(n_points: int):
    """Templates (n_points, m) and a (m, 3) array of centre, width, shape."""
    widths = np.unique(
        np.round(np.geomspace(2.5, max(3.0, n_points / 2.0), 14), 3)
    )
    index = np.arange(n_points, dtype=float)
    columns = []
    description = []

    for width in widths:
        half = width / 2.0
        low = int(np.ceil(half))
        high = int(np.floor(n_points - 1 - half))

        if high < low:
            continue

        step = max(1, int(round(width / 4.0)))
        centres = np.arange(low, high + 1, step, dtype=float)

        if centres[-1] != high:
            centres = np.append(centres, float(high))

        offset = (index[:, None] - centres[None, :]) / width

        columns.append(np.exp(-4.0 * np.log(2.0) * offset ** 2))
        description.extend((c, width, 0.0) for c in centres)

        columns.append(1.0 / (1.0 + 4.0 * offset ** 2))
        description.extend((c, width, 1.0) for c in centres)

    if not columns:
        raise ValueError("ROI too small for peak testing.")

    return np.concatenate(columns, axis=1), np.asarray(description)


class PeakEvidenceTester:
    """Reusable tester for spectra with n_points samples inside the ROI."""

    def __init__(
        self,
        n_points: int,
        baseline_degree: int,
        n_simulations: int = 1500,
        seed: int = 12345,
        flank_z: float = DEFAULT_FLANK_Z,
    ):
        if n_points < MIN_POINTS:
            raise ValueError(
                f"At least {MIN_POINTS} points in the ROI are required."
            )

        self.n_points = int(n_points)
        self.degree = int(baseline_degree)
        self.flank_z = float(flank_z)
        self.basis = _polynomial_basis(self.n_points, self.degree)

        grid = np.linspace(-1.0, 1.0, self.n_points)
        trend_degree = min(self.degree, 1)
        self.trend_design = np.vander(grid, trend_degree + 1, increasing=True)

        templates, description = _template_bank(self.n_points)
        residual_templates = templates - self.basis @ (self.basis.T @ templates)
        norms = np.sum(residual_templates ** 2, axis=0)
        keep = norms > 1e-9
        self.templates = residual_templates[:, keep]
        self.norms = norms[keep]
        self.description = description[keep]
        self.dof = self.n_points - self.degree - 2

        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((n_simulations, self.n_points))
        maxima, _, _ = self._best_template(noise)
        self.null_loc, self.null_scale = gumbel_r.fit(maxima)

    def _best_template(self, spectra):
        spectra = np.atleast_2d(np.asarray(spectra, dtype=float))
        residual = spectra - (spectra @ self.basis) @ self.basis.T
        rss0 = np.sum(residual ** 2, axis=1)

        best = np.full(spectra.shape[0], -np.inf)
        best_index = np.zeros(spectra.shape[0], dtype=int)
        best_rss1 = rss0.copy()

        for start in range(0, spectra.shape[0], 256):
            stop = start + 256
            part = residual[start:stop]
            correlation = part @ self.templates
            positive = correlation > 0.0
            reduction = np.where(positive, correlation ** 2 / self.norms, 0.0)
            rss1 = np.maximum(rss0[start:stop, None] - reduction, 1e-300)
            t_values = np.where(
                positive,
                correlation / np.sqrt(rss1 / self.dof * self.norms),
                -np.inf,
            )
            index = np.argmax(t_values, axis=1)
            rows = np.arange(part.shape[0])
            best_index[start:stop] = index
            best[start:stop] = t_values[rows, index]
            best_rss1[start:stop] = rss1[rows, index]

        return best, best_index, best_rss1

    def _flanks_ok(self, spectra, best_index, rss1, t_values):
        """True where the data falls away on both sides of the best bump.

        The comparison is made after removing only a constant (or a straight
        line when the baseline degree is 1 or more), so curved backgrounds
        and ramps cannot pass as peaks.
        """
        spectra = np.atleast_2d(spectra)
        result = np.zeros(spectra.shape[0], dtype=bool)
        n = self.n_points
        index = np.arange(n)

        for k in range(spectra.shape[0]):
            if not np.isfinite(t_values[k]):
                continue

            centre, width, shape = self.description[best_index[k]]
            template = _template_values(n, centre, width, int(shape))
            design = np.column_stack([self.trend_design, template])
            coefficients, *_ = np.linalg.lstsq(design, spectra[k], rcond=None)
            corrected = spectra[k] - self.trend_design @ coefficients[:-1]

            top = np.abs(index - centre) <= max(width / 4.0, 0.5)
            left = (index >= centre - width) & (index <= centre - width / 2.0)
            right = (index <= centre + width) & (index >= centre + width / 2.0)

            if top.sum() < 1 or left.sum() < 2 or right.sum() < 2:
                continue

            sigma = np.sqrt(rss1[k] / self.dof)
            top_mean = corrected[top].mean()
            ok = True

            for flank in (left, right):
                error = sigma * np.sqrt(1.0 / top.sum() + 1.0 / flank.sum())
                z = (top_mean - corrected[flank].mean()) / max(error, 1e-300)
                ok = ok and (z >= self.flank_z)

            result[k] = ok

        return result

    def test(self, spectra):
        """Test for upward peaks.

        Returns (t_max, p_value, flanks_ok, best_template_index).
        """
        spectra = np.atleast_2d(np.asarray(spectra, dtype=float))
        t_values, index, rss1 = self._best_template(spectra)
        p_values = gumbel_r.sf(t_values, loc=self.null_loc, scale=self.null_scale)
        p_values = np.where(np.isfinite(t_values), p_values, 1.0)
        flanks = self._flanks_ok(spectra, index, rss1, t_values)
        p_values = np.where(flanks, p_values, 1.0)
        return t_values, p_values, flanks, index

    def test_direction(self, spectra, direction: str = "Positive only"):
        """Test for peaks, dips, or both.

        Returns (t_max, p_value, flanks_ok, best_template_index, sign),
        where sign is +1 for a peak and -1 for a dip. With both directions
        the better result is kept and its p-value is doubled (capped at 1).
        """
        spectra = np.atleast_2d(np.asarray(spectra, dtype=float))
        signs = direction_signs(direction)

        if len(signs) == 1:
            sign = signs[0]
            t_values, p_values, flanks, index = self.test(sign * spectra)
            return (
                t_values,
                p_values,
                flanks,
                index,
                np.full(t_values.shape, sign, dtype=int),
            )

        t_up, p_up, flanks_up, index_up = self.test(spectra)
        t_down, p_down, flanks_down, index_down = self.test(-spectra)

        choose_up = p_up <= p_down

        return (
            np.where(choose_up, t_up, t_down),
            np.minimum(1.0, 2.0 * np.minimum(p_up, p_down)),
            np.where(choose_up, flanks_up, flanks_down),
            np.where(choose_up, index_up, index_down),
            np.where(choose_up, 1, -1),
        )


@lru_cache(maxsize=16)
def get_tester(n_points: int, baseline_degree: int) -> PeakEvidenceTester:
    return PeakEvidenceTester(n_points, baseline_degree)


def benjamini_hochberg(p_values) -> np.ndarray:
    """Return BH-adjusted q-values; NaN stays NaN."""
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan)
    finite = np.isfinite(p)
    values = p[finite]

    if values.size == 0:
        return q

    order = np.argsort(values)
    ranked = values[order] * values.size / (np.arange(values.size) + 1.0)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(ranked, 1.0)
    q[finite] = adjusted
    return q


def roi_mask(x_values, roi_minimum=None, roi_maximum=None) -> np.ndarray:
    x = np.asarray(x_values, dtype=float).reshape(-1)

    if roi_minimum is None or roi_maximum is None:
        return np.ones(x.shape, dtype=bool)

    low, high = sorted((float(roi_minimum), float(roi_maximum)))
    return (x >= low) & (x <= high)


def evaluate_map_evidence(
    spectra,
    spectral_axis=None,
    calibrated_axes=None,
    roi_minimum=None,
    roi_maximum=None,
    baseline_type="Constant",
    valid_mask=None,
    progress_callback=None,
    peak_direction="Positive only",
):
    """Score every pixel of a (rows, columns, points) cube.

    Returns a dict of 2D arrays: t_score, p_value, q_value, reason and
    peak_sign (+1 peak, -1 dip, 0 where untested). Untestable pixels keep
    NaN and receive a reason string.
    """
    cube = np.asarray(spectra, dtype=float)
    size_y, size_x, _ = cube.shape
    degree = baseline_degree_from_name(baseline_type)

    t_score = np.full((size_y, size_x), np.nan)
    p_value = np.full((size_y, size_x), np.nan)
    peak_sign = np.zeros((size_y, size_x), dtype=int)
    reason = np.full((size_y, size_x), "", dtype=object)
    groups: dict[int, list] = {}

    for row in range(size_y):
        for column in range(size_x):
            if valid_mask is not None and not valid_mask[row, column]:
                reason[row, column] = "Pixel excluded before testing."
                continue

            axis = (
                calibrated_axes[row, column, :]
                if calibrated_axes is not None
                else spectral_axis
            )
            axis = np.asarray(axis, dtype=float).reshape(-1)
            mask = roi_mask(axis, roi_minimum, roi_maximum)
            n_points = int(np.count_nonzero(mask))

            if n_points < MIN_POINTS:
                reason[row, column] = "Too few points in the ROI for a peak test."
                continue

            values = cube[row, column, :][mask]

            if not np.all(np.isfinite(values)) or np.ptp(values) <= 0.0:
                reason[row, column] = (
                    "Spectrum is constant or contains invalid values."
                )
                continue

            order = np.argsort(axis[mask])
            groups.setdefault(n_points, []).append(
                (row, column, values[order])
            )

    total = sum(len(items) for items in groups.values())
    done = 0

    for n_points, items in groups.items():
        tester = get_tester(n_points, degree)
        block = np.vstack([values for _, _, values in items])
        t_values, p_values, _, _, signs = tester.test_direction(
            block,
            peak_direction,
        )

        for (row, column, _), t_item, p_item, sign_item in zip(
            items,
            t_values,
            p_values,
            signs,
        ):
            t_score[row, column] = t_item if np.isfinite(t_item) else 0.0
            p_value[row, column] = p_item
            peak_sign[row, column] = int(sign_item)

        done += len(items)

        if progress_callback is not None:
            progress_callback(done, total)

    return {
        "t_score": t_score,
        "p_value": p_value,
        "q_value": benjamini_hochberg(p_value),
        "reason": reason,
        "peak_sign": peak_sign,
    }