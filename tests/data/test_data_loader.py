# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Loading and reshaping the flat X and Y data files."""

import numpy as np
import pytest

from spectramap.core.errors import DataShapeError
from spectramap.data.data_loader import (
    describe_spectrum_blocks,
    load_complete_dataset,
    load_x_axis,
    load_y_data,
    reshape_y_data,
)


class TestLoadNumbers:
    def test_whitespace_commas_and_newlines(self, write_numbers):
        path = write_numbers("x.txt", "1 2 3\n4,5\n")

        assert load_x_axis(path) == pytest.approx([1, 2, 3, 4, 5])

    def test_negative_and_scientific_numbers(self, write_numbers):
        path = write_numbers("y.txt", "-1.5\n2e3\n0.25\n")

        assert load_y_data(path) == pytest.approx([-1.5, 2000.0, 0.25])

    def test_utf16_file_with_byte_order_mark(self, write_numbers):
        path = write_numbers("x.txt", "10\n20\n30\n", encoding="utf-16")

        assert load_x_axis(path) == pytest.approx([10, 20, 30])

    def test_returns_floats(self, write_numbers):
        path = write_numbers("x.txt", "1\n2\n")

        assert load_x_axis(path).dtype == float

    def test_missing_file(self, tmp_path):
        with pytest.raises(DataShapeError):
            load_x_axis(tmp_path / "absent.txt")

    def test_empty_file(self, write_numbers):
        with pytest.raises(DataShapeError):
            load_y_data(write_numbers("y.txt", ""))

    def test_a_folder_is_not_a_data_file(self, tmp_path):
        with pytest.raises(DataShapeError):
            load_y_data(tmp_path)


class TestReshapeYData:
    @pytest.fixture
    def flat(self, metadata):
        return np.arange(metadata.expected_y_values, dtype=float)

    def test_spectrum_per_pixel_keeps_each_spectrum_together(self, flat, metadata):
        spectra = reshape_y_data(flat, metadata)

        assert spectra.shape == (3, 4, 5)
        assert spectra[0, 1] == pytest.approx([5, 6, 7, 8, 9])
        assert spectra[2, 3] == pytest.approx([55, 56, 57, 58, 59])

    def test_spectral_point_per_scan_stores_points_in_blocks(self, flat, metadata):
        spectra = reshape_y_data(flat, metadata, "spectral_point_per_scan")

        assert spectra.shape == (3, 4, 5)
        for row in range(3):
            for column in range(4):
                for point in range(5):
                    expected = point * 12 + row * 4 + column
                    assert spectra[row, column, point] == expected

    def test_wrong_length_names_both_counts(self, metadata):
        with pytest.raises(DataShapeError, match="60.*59"):
            reshape_y_data(np.zeros(59), metadata)

    def test_unknown_ordering(self, flat, metadata):
        with pytest.raises(ValueError):
            reshape_y_data(flat, metadata, "sideways")

    def test_accepts_a_plain_list(self, metadata):
        spectra = reshape_y_data([0.0] * 60, metadata)

        assert spectra.shape == (3, 4, 5)


class TestDescribeSpectrumBlocks:
    @pytest.fixture
    def spectra(self):
        spectra = np.zeros((3, 4, 5))
        spectra[2, 3] = [0, 1, 9, 2, 0]
        return spectra

    def test_samples_four_corners_and_the_centre(self, spectra, metadata):
        x_axis = np.linspace(100, 500, 5)

        blocks = describe_spectrum_blocks(x_axis, spectra, metadata)

        assert [(b["row"], b["column"]) for b in blocks] == [
            (0, 0), (0, 3), (2, 0), (2, 3), (1, 2),
        ]

    def test_reports_peak_and_flat_positions(self, spectra, metadata):
        x_axis = np.linspace(100, 500, 5)

        last_corner = describe_spectrum_blocks(x_axis, spectra, metadata)[3]

        assert last_corner["peak_index"] == 2
        assert last_corner["peak_x"] == pytest.approx(300.0)
        assert last_corner["maximum"] == 9.0
        assert last_corner["point_count"] == 5
        assert (last_corner["flat_start"], last_corner["flat_end"]) == (55, 59)

    def test_flat_positions_are_unknown_for_block_ordering(self, spectra, metadata):
        x_axis = np.linspace(100, 500, 5)

        blocks = describe_spectrum_blocks(
            x_axis, spectra, metadata, "spectral_point_per_scan"
        )

        assert all(b["flat_start"] is None and b["flat_end"] is None for b in blocks)

    def test_x_axis_length_must_match_the_header(self, spectra, metadata):
        with pytest.raises(DataShapeError):
            describe_spectrum_blocks(np.arange(4.0), spectra, metadata)


class TestLoadCompleteDataset:
    @pytest.fixture
    def files(self, write_header, write_numbers):
        header = write_header()
        x_axis = write_numbers("x.txt", "\n".join(map(str, np.linspace(100, 500, 5))))
        y_data = write_numbers("y.txt", "\n".join(map(str, range(60))))
        return header, x_axis, y_data

    def test_loads_and_shapes_everything(self, files):
        dataset = load_complete_dataset(*files)

        assert dataset.spectra.shape == (3, 4, 5)
        assert dataset.spectral_axis == pytest.approx(np.linspace(100, 500, 5))
        assert dataset.x_coordinates.shape == (3, 4)
        assert dataset.y_coordinates.shape == (3, 4)

    def test_each_pixel_gets_its_own_block_of_values(self, files):
        dataset = load_complete_dataset(*files)

        assert dataset.spectra[1, 2] == pytest.approx([30, 31, 32, 33, 34])

    def test_remembers_the_source_files(self, files):
        dataset = load_complete_dataset(*files)

        assert len(dataset.source_files) == 3

    def test_too_few_y_values(self, write_header, write_numbers):
        header = write_header()
        x_axis = write_numbers("x.txt", "1 2 3 4 5")
        y_data = write_numbers("y.txt", "\n".join(map(str, range(59))))

        with pytest.raises(DataShapeError):
            load_complete_dataset(header, x_axis, y_data)

    def test_x_axis_that_is_not_monotonic(self, write_header, write_numbers):
        header = write_header()
        x_axis = write_numbers("x.txt", "1 3 2 4 5")
        y_data = write_numbers("y.txt", "\n".join(map(str, range(60))))

        with pytest.raises(DataShapeError):
            load_complete_dataset(header, x_axis, y_data)
