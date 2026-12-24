# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The measured example data in examples/experimental loads as documented."""

import re
from pathlib import Path

import numpy as np
import pytest

from spectramap import cli
from spectramap.data.data_loader import load_x_axis, load_y_data
from spectramap.data.one_d_loader import create_one_d_dataset_from_arrays
from spectramap.workflows import one_d, two_d

BASE = Path(__file__).resolve().parents[1] / "examples" / "experimental"

pytestmark = pytest.mark.skipif(not BASE.is_dir(), reason="the examples folder is not part of this checkout")

RAMAN = sorted((BASE / "raman_1d").glob("*/*.txt"))
PL = sorted(path.parent for path in (BASE / "pl_1d").glob("*/*_x.txt"))
MAPS = sorted(path.parent for path in BASE.glob("*_map_2d/*/*_header.txt"))


def test_the_expected_files_are_present():
    assert (len(RAMAN), len(PL), len(MAPS)) == (11, 2, 2)


@pytest.mark.parametrize("path", RAMAN, ids=lambda path: path.name)
def test_a_raman_spectrum_loads(path):
    dataset = one_d.load_dataset(path)

    assert dataset.point_count == 1024
    assert np.all(np.diff(dataset.x_values) > 0) and np.all(np.isfinite(dataset.y_values))


@pytest.mark.parametrize("folder", PL, ids=lambda folder: folder.name)
def test_a_pl_spectrum_loads_from_separate_x_and_y_files(folder):
    x = load_x_axis(next(folder.glob("*_x.txt")))
    y = load_y_data(next(folder.glob("*_y.txt")))

    dataset = create_one_d_dataset_from_arrays(x, y, dataset_name=folder.name)

    assert x.size == y.size == dataset.point_count == 1340
    assert np.all(np.isfinite(dataset.y_values))


@pytest.mark.parametrize("folder", MAPS, ids=lambda folder: f"{folder.parent.name}/{folder.name}")
def test_a_measured_map_loads(folder):
    loaded = two_d.load_map_folder(folder)

    assert loaded.spectra.shape == (30, 30, 1024)
    assert np.all(np.isfinite(loaded.spectra))


FITS = (
    ("hbn_on_sio2/hbn_on_sio2_04_532nm_50x_2s_acc20_nd100.txt", ("1330", "1400"), "1", (1365.7,)),
    (
        "mos2_on_sio2/mos2_on_sio2_01_sample2_bulk_532nm_40mw_nd100_50x_na0p75_2s_acc20.txt",
        ("365", "430"),
        "2",
        (378.4, 403.8),
    ),
)


@pytest.mark.parametrize("name, roi, peaks, centres", FITS, ids=["hbn", "mos2_bulk"])
def test_the_documented_fits_find_the_known_lines(name, roi, peaks, centres, tmp_path, capsys):
    code = cli.main(
        ["fit1d", str(BASE / "raman_1d" / name), "--roi", *roi, "--peaks", peaks, "--output-dir", str(tmp_path)]
    )
    out = capsys.readouterr().out

    found = [float(value) for value in re.findall(r"Peak \d+: center ([-\d.]+)", out)]

    assert code == 0 and len(found) == len(centres)
    assert found == pytest.approx(centres, abs=0.5)
    assert float(re.search(r"R squared ([\d.]+)", out).group(1)) > 0.97
