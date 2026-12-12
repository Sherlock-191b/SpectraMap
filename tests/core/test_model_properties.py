# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Derived properties of the core data models and the property lookup of FitResultMap.

The properties are called on small stand-in objects, so the tests do not depend on
how the full dataclasses are constructed.
"""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.core import data_models, two_d_models


def owner(module, attribute):
    for candidate in vars(module).values():
        if inspect.isclass(candidate) and candidate.__module__ == module.__name__ and attribute in vars(candidate):
            return candidate
    pytest.fail(f"no class in {module.__name__} defines {attribute}")


def prop(cls, name, **values):
    return vars(cls)[name].fget(SimpleNamespace(**values))


class TestSpectralPointCount:
    @pytest.mark.parametrize("shape, count", [((4, 7), 7), ((2, 3, 5), 5), ((9,), 9)])
    def test_the_last_axis_is_the_spectrum(self, shape, count):
        cls = owner(data_models, "spectral_point_count")

        assert prop(cls, "spectral_point_count", spectra=np.zeros(shape)) == count


class TestHeaderProperties:
    def test_pixel_count(self):
        cls = owner(two_d_models, "scan_extent")

        assert prop(cls, "pixel_count", size_x=3, size_y=4) == 12

    def test_the_legacy_scan_extent_starts_at_zero(self):
        cls = owner(two_d_models, "scan_extent")

        extent = prop(cls, "scan_extent", scan_width=10, scan_height=4)

        assert len(extent) == 4 and extent[:2] == (0.0, 10.0) and all(isinstance(v, float) for v in extent)


class TestCalibratedDatasetProperties:
    cls = None

    @pytest.fixture
    def values(self):
        return dict(metadata=SimpleNamespace(size_x=3, size_y=2), raw_spectral_axis=[100, 200, 300, 400], spectra=np.zeros((2, 3, 4)))

    @pytest.fixture(autouse=True)
    def find_class(self):
        TestCalibratedDatasetProperties.cls = owner(two_d_models, "spatial_shape")

    def test_the_spectral_axis_is_returned_as_floats(self, values):
        axis = prop(self.cls, "spectral_axis", **values)

        assert axis.dtype == float and axis.tolist() == [100.0, 200.0, 300.0, 400.0]

    def test_counts_and_shape(self, values):
        assert prop(self.cls, "spectral_point_count", **values) == 4
        assert prop(self.cls, "pixel_count", **values) == 6
        assert prop(self.cls, "spatial_shape", **values) == (2, 3)

    def test_pixel_index_coordinates(self, values):
        assert prop(self.cls, "x_coordinates", **values).tolist() == [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]]
        assert prop(self.cls, "y_coordinates", **values).tolist() == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]


class TestFitResultMapLookup:
    @pytest.fixture
    def fake(self):
        cls = owner(two_d_models, "get_property")
        fake = SimpleNamespace(fwhm=[[1, 2], [3, 4]], components=["a"], baseline_mode="Linear", component_labeling="x", empty=None,
                               _NON_NUMERIC=cls._NON_NUMERIC)
        return cls, fake

    def test_a_numeric_property_is_returned_as_an_array(self, fake):
        cls, instance = fake

        values = vars(cls)["get_property"](instance, "fwhm")

        assert isinstance(values, np.ndarray) and values.tolist() == [[1, 2], [3, 4]]

    def test_an_unknown_property(self, fake):
        cls, instance = fake

        with pytest.raises(KeyError, match="Unknown fitted property: nope"):
            vars(cls)["get_property"](instance, "nope")

    def test_a_property_without_data(self, fake):
        cls, instance = fake

        with pytest.raises(KeyError, match="not a numeric map: empty"):
            vars(cls)["get_property"](instance, "empty")

    @pytest.mark.parametrize("name", ["components", "baseline_mode", "component_labeling"])
    def test_text_and_structure_properties_are_not_maps(self, fake, name):
        cls, instance = fake

        assert name in cls._NON_NUMERIC
        with pytest.raises(KeyError, match=f"not a numeric map: {name}"):
            vars(cls)["get_property"](instance, name)


class TestActiveDataset:
    def active(self, **values):
        cls = owner(two_d_models, "active_dataset")
        return prop(cls, "active_dataset", **values)

    def test_the_calibrated_data_is_used_once_calibration_is_applied(self):
        assert self.active(is_calibrated=True, calibrated_dataset="calibrated", spectral_dataset="raw") == "calibrated"

    def test_the_raw_data_is_used_otherwise(self):
        assert self.active(is_calibrated=False, calibrated_dataset="calibrated", spectral_dataset="raw") == "raw"

    def test_a_missing_calibrated_dataset_falls_back_to_the_raw_data(self):
        assert self.active(is_calibrated=True, calibrated_dataset=None, spectral_dataset="raw") == "raw"
