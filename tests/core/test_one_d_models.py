# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""1D dataset, results and analysis-state models."""

import numpy as np
import pytest

from spectramap.core.constants import DUPLICATE_X_AVERAGE, DUPLICATE_X_ERROR
from spectramap.core.errors import DataShapeError, DataValidationError, DuplicateXError
from spectramap.core.one_d_models import (
    BaselineResult,
    ModelCandidate,
    ModelComparison,
    OneDAnalysisState,
    OneDDataset,
    OneDPeakFitResult,
)


class TestDatasetConstruction:
    def test_lists_become_float_arrays(self):
        dataset = OneDDataset([1, 2, 3], [4, 5, 6])

        assert dataset.x_values.dtype == float
        assert dataset.y_values.tolist() == [4.0, 5.0, 6.0]

    def test_two_dimensional_input_is_flattened(self):
        dataset = OneDDataset(np.array([[1, 2, 3]]), np.array([[4, 5, 6]]))

        assert dataset.x_values.shape == (3,)

    def test_unequal_lengths(self):
        with pytest.raises(DataShapeError):
            OneDDataset([1, 2, 3], [1, 2])

    def test_empty_arrays(self):
        with pytest.raises(DataValidationError):
            OneDDataset([], [])

    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_non_finite_x(self, bad):
        with pytest.raises(DataValidationError):
            OneDDataset([1, bad, 3], [1, 2, 3])

    @pytest.mark.parametrize("bad", [np.nan, -np.inf])
    def test_non_finite_y(self, bad):
        with pytest.raises(DataValidationError):
            OneDDataset([1, 2, 3], [1, bad, 3])

    def test_defaults(self):
        dataset = OneDDataset([1, 2], [3, 4])

        assert (dataset.x_label, dataset.y_label) == ("X", "Y")
        assert dataset.source_path is None
        assert dataset.metadata == {}


class TestFromArrays:
    def test_sorts_by_x_and_y_follows(self):
        dataset = OneDDataset.from_arrays([3, 1, 2], [9, 1, 4])

        assert dataset.x_values.tolist() == [1.0, 2.0, 3.0]
        assert dataset.y_values.tolist() == [1.0, 4.0, 9.0]

    def test_metadata_records_whether_sorting_happened(self):
        unsorted = OneDDataset.from_arrays([3, 1, 2], [9, 1, 4])
        already = OneDDataset.from_arrays([1, 2, 3], [1, 4, 9])

        assert unsorted.metadata["sorted_on_import"] is True
        assert already.metadata["sorted_on_import"] is False

    def test_repeated_x_raises_by_default(self):
        with pytest.raises(DuplicateXError):
            OneDDataset.from_arrays([1, 2, 2, 3], [1, 2, 3, 4])

    def test_explicit_error_policy(self):
        with pytest.raises(DuplicateXError):
            OneDDataset.from_arrays([1, 1], [1, 2], duplicate_policy=DUPLICATE_X_ERROR)

    def test_average_policy_merges_repeated_x(self):
        dataset = OneDDataset.from_arrays(
            [1, 2, 2, 3], [10, 20, 40, 30], duplicate_policy=DUPLICATE_X_AVERAGE
        )

        assert dataset.x_values.tolist() == [1.0, 2.0, 3.0]
        assert dataset.y_values.tolist() == [10.0, 30.0, 30.0]
        assert dataset.metadata["repeated_x_values_averaged"] == 1

    def test_average_policy_counts_every_removed_row(self):
        dataset = OneDDataset.from_arrays(
            [1, 1, 1, 2], [3, 6, 9, 5], duplicate_policy=DUPLICATE_X_AVERAGE
        )

        assert dataset.y_values.tolist() == [6.0, 5.0]
        assert dataset.metadata["repeated_x_values_averaged"] == 2

    def test_no_repeats_records_zero(self):
        assert OneDDataset.from_arrays([1, 2], [1, 2]).metadata["repeated_x_values_averaged"] == 0

    def test_unequal_lengths(self):
        with pytest.raises(DataShapeError):
            OneDDataset.from_arrays([1, 2, 3], [1, 2])

    def test_non_finite_values(self):
        with pytest.raises(DataValidationError):
            OneDDataset.from_arrays([1, 2, 3], [1, np.nan, 3])

    def test_extra_fields_and_metadata_are_kept(self):
        dataset = OneDDataset.from_arrays(
            [1, 2], [3, 4],
            dataset_name="sample", x_label="Shift", x_unit="cm-1",
            metadata={"instrument": "Raman"},
        )

        assert dataset.dataset_name == "sample"
        assert dataset.x_axis_text == "Shift (cm-1)"
        assert dataset.metadata["instrument"] == "Raman"
        assert "sorted_on_import" in dataset.metadata

    def test_callers_metadata_dict_is_not_modified(self):
        metadata = {"a": 1}

        OneDDataset.from_arrays([2, 1], [1, 2], metadata=metadata)

        assert metadata == {"a": 1}


class TestDatasetProperties:
    @pytest.fixture
    def dataset(self):
        return OneDDataset([1, 2, 4], [10, -5, 7], x_label="Shift", x_unit="cm-1", y_label="Counts")

    def test_axis_text_with_and_without_unit(self, dataset):
        assert dataset.x_axis_text == "Shift (cm-1)"
        assert dataset.y_axis_text == "Counts"

    def test_point_count_and_ranges(self, dataset):
        assert dataset.point_count == 3
        assert dataset.x_range == (1.0, 4.0)
        assert dataset.y_range == (-5.0, 10.0)

    def test_is_sorted_requires_strictly_increasing_x(self):
        assert OneDDataset([1, 2, 3], [1, 1, 1]).is_sorted
        assert not OneDDataset([1, 1, 3], [1, 1, 1]).is_sorted
        assert not OneDDataset([3, 2, 1], [1, 1, 1]).is_sorted


class TestResultModels:
    def test_baseline_result_converts_lists(self):
        result = BaselineResult(method="Linear", baseline_values=[1, 2], corrected_values=[3, 4])

        assert result.baseline_values.dtype == float
        assert result.corrected_values.tolist() == [3.0, 4.0]

    def test_baseline_defaults(self):
        result = BaselineResult()

        assert result.method == "None"
        assert result.baseline_values is None

    def test_fit_result_converts_curves(self):
        result = OneDPeakFitResult(
            total_fitted_curve=[1, 2, 3],
            component_curves=[[1, 0, 0], [0, 1, 0]],
            baseline_curve=[0, 0, 0],
            residual=[0.1, 0.2, 0.3],
        )

        assert result.total_fitted_curve.dtype == float
        assert all(isinstance(curve, np.ndarray) for curve in result.component_curves)
        assert result.residual.tolist() == pytest.approx([0.1, 0.2, 0.3])

    def test_fit_result_starts_unfitted(self):
        result = OneDPeakFitResult()

        assert result.fit_status == "not_fitted"
        assert result.peak_results == []
        assert result.warnings == []

    def test_defaults_are_not_shared_between_instances(self):
        first, second = OneDPeakFitResult(), OneDPeakFitResult()

        first.warnings.append("odd")

        assert second.warnings == []


class TestModelComparison:
    @pytest.fixture
    def comparison(self):
        candidates = [ModelCandidate(count, OneDPeakFitResult()) for count in (1, 2, 3)]
        return ModelComparison(candidates=candidates, best_index=1, next_best_index=2)

    def test_best_and_next_best(self, comparison):
        assert comparison.best.peak_count == 2
        assert comparison.next_best.peak_count == 3

    def test_no_selection(self):
        comparison = ModelComparison()

        assert comparison.best is None
        assert comparison.next_best is None

    def test_default_criterion(self):
        assert ModelComparison().criterion == "BIC"


class TestAnalysisState:
    def test_new_state_is_empty(self):
        state = OneDAnalysisState()

        assert state.dataset is None
        assert not state.roi.active
        assert state.processing_steps == []

    def test_processing_steps_are_recorded_in_order(self):
        state = OneDAnalysisState()

        state.add_processing_step("Import")
        state.add_processing_step("Baseline", {"method": "Linear"})

        assert [step["action"] for step in state.processing_steps] == ["Import", "Baseline"]
        assert state.processing_steps[1]["details"] == {"method": "Linear"}

    def test_step_details_are_copied(self):
        state = OneDAnalysisState()
        details = {"value": 1}

        state.add_processing_step("Step", details)
        details["value"] = 2

        assert state.processing_steps[0]["details"]["value"] == 1

    def test_clear_derived_results_keeps_data_roi_and_steps(self):
        state = OneDAnalysisState(dataset=OneDDataset([1, 2], [3, 4]))
        state.roi.set_bounds(1.0, 2.0)
        state.baseline_result = BaselineResult()
        state.fit_result = OneDPeakFitResult()
        state.comparison = ModelComparison()
        state.add_processing_step("Fit")

        state.clear_derived_results()

        assert state.baseline_result is None
        assert state.fit_result is None
        assert state.comparison is None
        assert state.detected_peaks == []
        assert state.dataset is not None
        assert state.roi.active
        assert len(state.processing_steps) == 1
