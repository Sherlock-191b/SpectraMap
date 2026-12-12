# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Automatic peak-count selection for one 1D region, without any GUI.

Fits one through five peaks, seeding each fit from the residual and
derivative structure of the previous one, then applies the sequential,
scale-free tests of one_d_model_selection to recommend a peak count.
"""

from __future__ import annotations

import numpy as np

from ..core.constants import DEFAULT_PEAK_DIRECTION
from ..core.one_d_data_models import OneDPeakFitResult
from .one_d_model_selection import select_peak_count
from .one_d_peak_fitting import (
    derivative_seed_centers,
    fit_multiple_peaks,
    residual_seed_centers,
    split_peak_center_sets,
)


def limit_seed_center_sets(
    x_values,
    seed_center_sets: list[list[float]] | None,
    maximum_sets: int = 6,
) -> list[list[float]] | None:
    """Keep a small, diverse set of automatic multistart center seeds."""
    if not seed_center_sets:
        return None

    x_sorted = np.sort(
        x_values
    )

    x_steps = np.diff(
        x_sorted
    )

    positive_steps = x_steps[
        x_steps > 0
    ]

    if positive_steps.size:
        center_tolerance = max(
            3.0
            * float(
                np.median(
                    positive_steps
                )
            ),
            np.finfo(float).eps,
        )

    else:
        center_tolerance = 1e-12

    unique_sets = []

    for centers in seed_center_sets:
        numeric_centers = np.asarray(
            centers,
            dtype=float,
        ).reshape(-1)

        if not np.all(
            np.isfinite(
                numeric_centers
            )
        ):
            continue

        numeric_centers = np.sort(
            numeric_centers
        )

        if any(
            np.allclose(
                numeric_centers,
                previous,
                rtol=0.0,
                atol=center_tolerance,
            )
            for previous in unique_sets
        ):
            continue

        unique_sets.append(
            numeric_centers
        )

        if len(
            unique_sets
        ) >= maximum_sets:
            break

    return [
        centers.tolist()
        for centers in unique_sets
    ]


def annotate_bic_improvement(
    result: OneDPeakFitResult,
    previous_result: OneDPeakFitResult | None,
):
    """Attach the BIC improvement over the previous candidate."""
    if (
        previous_result is None
        or previous_result.bic is None
        or result.bic is None
        or not np.isfinite(
            previous_result.bic
        )
        or not np.isfinite(
            result.bic
        )
    ):
        result.bic_improvement = None

        return

    result.bic_improvement = float(
        previous_result.bic - result.bic
    )


def run_auto_selection(
    x_values,
    y_values,
    model_name: str,
    baseline_mode: str,
    peak_direction: str = DEFAULT_PEAK_DIRECTION,
    report=None,
    is_cancelled=None,
) -> dict | None:
    """Fit one through five peaks and recommend lowest finite-BIC result."""
    all_results: dict[
        int,
        OneDPeakFitResult,
    ] = {}

    successful_results: dict[
        int,
        OneDPeakFitResult,
    ] = {}

    previous_result = None

    for peak_count in range(
        1,
        6,
    ):
        if is_cancelled is not None and is_cancelled():
            return None

        if report is not None:
            report(
                peak_count - 1,
                5,
                f"Fitting {peak_count} peak(s)...",
            )

        seed_centers = None

        seed_center_sets = None

        if (
            previous_result is not None
            and previous_result.fit_status == "success"
            and previous_result.residual is not None
        ):
            existing_centers = [
                peak.center
                for peak in previous_result.peak_results
                if peak.center is not None
            ]

            residual_candidates = residual_seed_centers(
                x_values,
                previous_result.residual,
                existing_centers,
                maximum_candidates=2,
                direction=peak_direction,
            )

            derivative_candidates = derivative_seed_centers(
                x_values,
                y_values,
                existing_centers,
                maximum_candidates=2,
                direction=peak_direction,
            )

            candidate_centers = []

            x_sorted = np.sort(
                x_values
            )

            x_steps = np.diff(
                x_sorted
            )

            positive_steps = x_steps[
                x_steps > 0
            ]

            if positive_steps.size:
                duplicate_tolerance = (
                    3.0
                    * float(
                        np.median(
                            positive_steps
                        )
                    )
                )

            else:
                duplicate_tolerance = 1e-12

            for center in (
                residual_candidates
                + derivative_candidates
            ):
                if not any(
                    np.isclose(
                        center,
                        existing,
                        rtol=0.0,
                        atol=duplicate_tolerance,
                    )
                    for existing in candidate_centers
                ):
                    candidate_centers.append(
                        center
                    )

            if candidate_centers:
                seed_center_sets = [
                    [
                        *existing_centers,
                        candidate_center,
                    ]
                    for candidate_center in candidate_centers
                ]

                seed_centers = seed_center_sets[0]

            split_center_sets = split_peak_center_sets(
                previous_result.peak_results,
                x_values,
                peak_count,
            )

            if split_center_sets:
                if seed_center_sets is None:
                    seed_center_sets = []

                seed_center_sets.extend(
                    split_center_sets
                )

            seed_center_sets = limit_seed_center_sets(x_values, seed_center_sets,
                maximum_sets=6,
            )

            if seed_center_sets:
                seed_centers = seed_center_sets[0]

        result = fit_multiple_peaks(
            x_values,
            y_values,
            model_name=model_name,
            baseline_mode=baseline_mode,
            peak_count=peak_count,
            seed_centers=seed_centers,
            seed_center_sets=seed_center_sets,
            peak_direction=peak_direction,
        )

        if result.fit_status == "success":
            annotate_bic_improvement(
                result,
                previous_result,
            )

        all_results[peak_count] = result

        if result.fit_status != "success":
            continue

        if result.bic is None:
            continue

        if not np.isfinite(
            result.bic
        ):
            continue

        successful_results[peak_count] = result

        previous_result = result

    if is_cancelled is not None and is_cancelled():
        return None

    if report is not None:
        report(
            5,
            5,
            "Selecting the best model...",
        )

    if not successful_results:
        raise RuntimeError(
            "No candidate peak model converged."
        )

    recommended_count, decisions, noise_sigma = select_peak_count(
        x_values,
        y_values,
        successful_results,
    )

    recommended_result = successful_results[recommended_count]

    rejected = [
        decision
        for decision in decisions
        if not decision.accepted
    ]

    if recommended_result.selection_status != "valid":
        selection_note = (
            "No fully valid candidate was found. "
            "The simplest successful model is shown provisionally."
        )

    elif rejected:
        selection_note = (
            f"Selection stopped before {rejected[0].peak_count} peaks: "
            f"{rejected[0].reason}. "
            f"Estimated noise level: {noise_sigma:.4g} (data units)."
        )

    else:
        selection_note = (
            "All tested peak counts passed the sequential tests. "
            f"Estimated noise level: {noise_sigma:.4g} (data units)."
        )

    return {
        "result": recommended_result,
        "selection_note": selection_note,
        "auto_results": all_results,
        "auto_decisions": {
            decision.peak_count: decision
            for decision in decisions
        },
        "recommended_peak_count": recommended_count,
    }
