# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Sequential, scale-free selection of the number of fitted peaks.

Every test uses a dimensionless quantity, so the decision does not depend
on the units or magnitude of the data:

* intensities are compared with a robust noise estimate,
* evidence is measured as a BIC difference,
* peak separation is measured in FWHM units (existing overlap test).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import f as f_distribution

MINIMUM_BIC_IMPROVEMENT = 10.0
MINIMUM_PEAK_SNR = 5.0
MINIMUM_HEIGHT_T_RATIO = 3.0
MINIMUM_MISFIT_REMOVAL = 0.5
DURBIN_WATSON_LIMIT = 1.5
RUNS_Z_LIMIT = -3.0
MINIMUM_ELBOW_RATIO = 2.0
NOISE_FLOOR_SIGMAS = 3.5
UNRESOLVED_SEPARATION_RATIO = 0.75
MINIMUM_SEPARATION_RATIO = 0.5
MINIMUM_SEPARATION_SIGNIFICANCE = 3.0
WELL_SEPARATED_RATIO = 1.5

_EPS = float(np.finfo(float).eps)


@dataclass
class CandidateDecision:
    peak_count: int
    accepted: bool
    reason: str


def estimate_noise(x_values, y_values) -> float:
    """Return a robust white-noise sigma from second differences.

    For white noise the variance of y[i+1] - 2*y[i] + y[i-1] is 6*sigma^2.
    The median absolute deviation ignores smooth peaks and isolated spikes.
    """
    x = np.asarray(x_values, dtype=float).reshape(-1)
    y = np.asarray(y_values, dtype=float).reshape(-1)

    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]

    if y.size < 5:
        return _EPS

    y = y[np.argsort(x, kind="stable")]

    second = y[2:] - 2.0 * y[1:-1] + y[:-2]

    mad = float(np.median(np.abs(second - np.median(second))))

    sigma = 1.4826 * mad / math.sqrt(6.0)

    floor = 1e-9 * max(float(np.ptp(y)), _EPS)

    return max(sigma, floor)

def _noise_floor_tolerance(point_count: int) -> float:
    """Allowed ratio of RSS to the noise floor for a noise-limited fit.

    The floor n * sigma^2 is uncertain from the chi-square spread of the
    residual (relative variance 2/n) and from the noise estimate itself
    (about 5.4/n), so the combined relative variance is 7.4/n.
    """
    n = max(int(point_count), 3)

    return 1.0 + NOISE_FLOOR_SIGMAS * math.sqrt(7.4 / n)

def _misfit_problem(previous, candidate, sigma: float, point_count: int, require_removal: bool = True):
    """Return a reason when the added peak does not remove real misfit.

    A perfect fit still leaves n * sigma^2 of residual. Only the part of the
    previous residual sum of squares above that floor is real misfit.

    When the previous model already fits to within the noise, no peak is
    added. The share of the misfit that the added peak must remove applies
    only when require_removal is true. A peak that is well separated from
    the others is an independent feature and is judged by its own evidence
    (BIC, height against the noise, height uncertainty); a peak added next
    to another one can mimic a wrong line shape, so it must also remove
    most of the misfit.
    """
    if previous.rss is None or candidate.rss is None:
        return None

    n = max(int(point_count), 3)

    floor = n * sigma * sigma

    tolerance = _noise_floor_tolerance(n)

    previous_rss = float(previous.rss)

    if previous_rss <= floor * tolerance:
        return "the previous model already fits to within the noise"

    if not require_removal:
        return None

    removed = (previous_rss - float(candidate.rss)) / (previous_rss - floor)

    if removed < MINIMUM_MISFIT_REMOVAL:
        return (
            f"it removes only {100.0 * removed:.0f}% of the misfit left "
            f"above the noise (at least "
            f"{100.0 * MINIMUM_MISFIT_REMOVAL:.0f}% needed)"
        )

    return None

def _close_pair_problem(candidate, previous):
    """Return a reason when an added close pair cannot be separated."""
    if (
        candidate.unresolved_overlap_count
        <= previous.unresolved_overlap_count
    ):
        return None

    peaks = sorted(
        [
            peak
            for peak in candidate.peak_results
            if (
                peak.center is not None
                and peak.fwhm is not None
                and np.isfinite(peak.center)
                and np.isfinite(peak.fwhm)
                and peak.fwhm > 0.0
            )
        ],
        key=lambda peak: float(peak.center),
    )

    for left, right in zip(peaks[:-1], peaks[1:]):
        spacing = abs(float(right.center) - float(left.center))

        mean_fwhm = (float(left.fwhm) + float(right.fwhm)) / 2.0

        ratio = spacing / max(mean_fwhm, _EPS)

        if ratio >= UNRESOLVED_SEPARATION_RATIO:
            continue

        if ratio < MINIMUM_SEPARATION_RATIO:
            return (
                f"two components are only {ratio:.2f} FWHM apart "
                f"(at least {MINIMUM_SEPARATION_RATIO} needed)"
            )

        left_error = getattr(left, "center_error", None)
        right_error = getattr(right, "center_error", None)

        if (
            left_error is None
            or right_error is None
            or not np.isfinite(left_error)
            or not np.isfinite(right_error)
            or (left_error <= 0.0 and right_error <= 0.0)
        ):
            return (
                f"two components are {ratio:.2f} FWHM apart and their "
                "center uncertainty is unavailable"
            )

        significance = spacing / math.hypot(
            float(left_error),
            float(right_error),
        )

        if significance < MINIMUM_SEPARATION_SIGNIFICANCE:
            return (
                f"two components are {ratio:.2f} FWHM apart and their "
                f"centers differ by only {significance:.1f} standard errors "
                f"(at least {MINIMUM_SEPARATION_SIGNIFICANCE:.0f} needed)"
            )

    return None

def _well_separated(candidate) -> bool:
    """True when every neighbouring pair is at least WELL_SEPARATED_RATIO linewidths apart.

    The linewidth of a pair is the larger of the two FWHMs. A peak that far
    from the others cannot imitate a wrong line shape, so the share-of-misfit
    and elbow tests, which exist to catch that, are not applied to it.
    """
    peaks = sorted(
        [
            peak
            for peak in candidate.peak_results
            if (
                peak.center is not None
                and peak.fwhm is not None
                and np.isfinite(peak.center)
                and np.isfinite(peak.fwhm)
                and peak.fwhm > 0.0
            )
        ],
        key=lambda peak: float(peak.center),
    )

    if len(peaks) < 2 or len(peaks) != len(candidate.peak_results):
        return False

    return all(
        abs(float(right.center) - float(left.center))
        >= WELL_SEPARATED_RATIO * max(float(left.fwhm), float(right.fwhm))
        for left, right in zip(peaks[:-1], peaks[1:])
    )


def _failure_reason(candidate, previous, sigma: float, point_count: int):
    """Return why a candidate is rejected, or None when it passes."""
    if candidate.selection_status != "valid":
        return "it contains weak, edge, narrow or broad components"

    improvement = float(previous.bic) - float(candidate.bic)

    if improvement < MINIMUM_BIC_IMPROVEMENT:
        return (
            f"BIC improved by only {improvement:.1f} "
            f"(at least {MINIMUM_BIC_IMPROVEMENT:.0f} needed)"
        )

    misfit_reason = _misfit_problem(
        previous,
        candidate,
        sigma,
        point_count,
        require_removal=not _well_separated(candidate),
    )

    if misfit_reason is not None:
        return misfit_reason

    heights = [
        abs(float(peak.height))
        for peak in candidate.peak_results
        if peak.height is not None and np.isfinite(peak.height)
    ]

    if heights:
        weakest = min(heights) / sigma

        if weakest < MINIMUM_PEAK_SNR:
            return (
                f"the weakest component is only {weakest:.1f} noise units "
                f"tall (at least {MINIMUM_PEAK_SNR:.0f} needed)"
            )

    for peak in candidate.peak_results:
        height = getattr(peak, "height", None)
        error = getattr(peak, "height_error", None)

        if (
            height is not None
            and error is not None
            and np.isfinite(height)
            and np.isfinite(error)
            and error > 0.0
            and abs(float(height)) / float(error) < MINIMUM_HEIGHT_T_RATIO
        ):
            return "a component height is not statistically significant"

    return _close_pair_problem(candidate, previous)

def _log_drop(results: dict, count: int):
    """Return ln(RSS(count - 1) / RSS(count)), or None when undefined."""
    previous = results.get(count - 1)
    current = results.get(count)

    if previous is None or current is None:
        return None

    if previous.rss is None or current.rss is None:
        return None

    if previous.rss <= 0.0 or current.rss <= 0.0:
        return None

    return math.log(float(previous.rss) / float(current.rss))


def _elbow_problem(results: dict, count: int, sigma: float, point_count: int):
    """Require the step to be followed by a plateau of smaller improvements.

    A wrong line shape makes every added peak keep improving the fit by a
    similar amount. A real peak is followed by improvements that shrink
    toward the noise level.
    """
    drop = _log_drop(results, count)

    if drop is None:
        return None

    later = [
        value
        for value in (
            _log_drop(results, other)
            for other in sorted(results)
            if other > count
        )
        if value is not None
    ]

    if later:
        smallest = min(later)

        if smallest > 0.0 and drop < MINIMUM_ELBOW_RATIO * smallest:
            return (
                f"the improvement from adding it ({drop:.2f} in log RSS) "
                f"is not clearly larger than from larger models "
                f"({smallest:.2f}), which suggests the line shape does "
                "not match the data"
            )

        return None

    rss = results[count].rss

    floor = point_count * sigma * sigma

    if rss is None or float(rss) <= floor * _noise_floor_tolerance(point_count):
        return None

    return (
        "no larger model was tested to confirm it, and the fit is still "
        "above the noise level"
    )

def select_peak_count(x_values, y_values, results: dict):
    """Pick the largest peak count whose every step passes the tests.

    results maps peak count to a successful fit result with a finite BIC.
    Returns (accepted_count, decisions, noise_sigma).
    """
    counts = sorted(results)

    if not counts:
        raise ValueError("No candidate models are available.")

    sigma = estimate_noise(x_values, y_values)
    point_count = int(np.asarray(y_values).size)

    accepted = counts[0]

    decisions = [
        CandidateDecision(accepted, True, "simplest candidate"),
    ]

    stop_reason = None

    for count in counts[1:]:
        if stop_reason is not None:
            decisions.append(
                CandidateDecision(
                    count,
                    False,
                    f"not considered; selection stopped at {accepted} peaks",
                )
            )
            continue

        if count != accepted + 1:
            reason = "the next peak count did not converge"
        else:
            reason = _failure_reason(
                results[count],
                results[accepted],
                sigma,
                point_count,
            )

            if reason is None and not _well_separated(results[count]):
                reason = _elbow_problem(
                    results,
                    count,
                    sigma,
                    point_count,
                )

        if reason is None:
            accepted = count
            decisions.append(
                CandidateDecision(count, True, "passed all tests")
            )
        else:
            stop_reason = reason
            decisions.append(CandidateDecision(count, False, reason))

    return accepted, decisions, sigma

def runs_test_z(residual):
    """Return the Wald-Wolfowitz runs-test z score of residual signs.

    Strongly negative values mean too few sign changes, which indicates
    structure left in the residual. Returns None when the test is undefined.
    """
    if residual is None:
        return None

    values = np.asarray(residual, dtype=float).reshape(-1)
    values = values[np.isfinite(values) & (values != 0.0)]

    if values.size < 10:
        return None

    signs = values > 0.0

    positive = int(np.count_nonzero(signs))
    negative = int(signs.size - positive)

    if positive == 0 or negative == 0:
        return None

    total = positive + negative

    runs = 1 + int(np.count_nonzero(signs[1:] != signs[:-1]))

    mean = 2.0 * positive * negative / total + 1.0

    variance = (mean - 1.0) * (mean - 2.0) / (total - 1.0)

    if variance <= 0.0:  # pragma: no cover
        return None

    return float((runs - mean) / math.sqrt(variance))


def residual_structure_message(result):
    """Return a warning when the fit residual still shows structure."""
    reasons = []

    durbin_watson = getattr(result, "durbin_watson", None)

    if (
        durbin_watson is not None
        and np.isfinite(durbin_watson)
        and durbin_watson < DURBIN_WATSON_LIMIT
    ):
        reasons.append(
            f"Durbin-Watson = {durbin_watson:.2f} "
            f"(below {DURBIN_WATSON_LIMIT})"
        )

    z_score = runs_test_z(getattr(result, "residual", None))

    if z_score is not None and z_score < RUNS_Z_LIMIT:
        reasons.append(
            f"runs test z = {z_score:.1f} (below {RUNS_Z_LIMIT})"
        )

    if not reasons:
        return None

    return (
        "The residuals still show structure ("
        + "; ".join(reasons)
        + "). The line shape may not match the data, or a component "
        "may be missing. Try Pseudo-Voigt or review the residual plot."
    )


def next_best_candidate(results: dict, decisions: dict, recommended_count: int):
    """Return (count, bic_difference, reason) for the next best valid model.

    bic_difference is the candidate BIC minus the recommended BIC.
    reason is why selection did not choose it, or None.
    """
    recommended = results.get(recommended_count)

    if recommended is None or recommended.bic is None:
        return None

    others = [
        (count, result)
        for count, result in results.items()
        if (
            count != recommended_count
            and result.fit_status == "success"
            and result.selection_status == "valid"
            and result.bic is not None
            and np.isfinite(result.bic)
        )
    ]

    if not others:
        return None

    count, result = min(others, key=lambda item: float(item[1].bic))

    decision = decisions.get(count)

    reason = (
        decision.reason
        if decision is not None and not decision.accepted
        else None
    )

    return count, float(result.bic) - float(recommended.bic), reason

def f_test_p_value(previous, candidate, point_count: int):
    """Return the nested-model F-test p-value for the added peak(s).

    F = ((RSS_prev - RSS_new) / extra_parameters) / (RSS_new / dof_new).
    Returns None when the test is undefined.
    """
    if (
        previous is None
        or previous.rss is None
        or candidate.rss is None
        or previous.parameter_count is None
        or candidate.parameter_count is None
    ):
        return None

    extra = int(candidate.parameter_count) - int(previous.parameter_count)

    dof = int(point_count) - int(candidate.parameter_count)

    if extra <= 0 or dof <= 0:
        return None

    rss_new = float(candidate.rss)

    if rss_new <= 0.0:
        return 0.0

    numerator = (float(previous.rss) - rss_new) / extra

    if numerator <= 0.0:
        return 1.0

    statistic = numerator / (rss_new / dof)

    return float(f_distribution.sf(statistic, extra, dof))