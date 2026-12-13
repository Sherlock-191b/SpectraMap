# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The committed synthetic examples: the README commands recover the true parameters."""

import csv
import json
from pathlib import Path

import pytest

from spectramap import cli
from spectramap.synthetic import make_tmd_map

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "synthetic"


def _table(path):
    lines = [
        line
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    return list(csv.DictReader(lines))


def _comment(path, key):
    line = next(line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.startswith(key))

    return float(line.split(":", 1)[1])


def _component(truth, name):
    return next(item for item in truth["components"] if item["name"] == name)


def test_the_raman_example_recovers_both_mos2_lines(tmp_path):
    folder = EXAMPLES / "raman_1d"
    truth = json.loads((folder / "mos2_on_sio2_truth.json").read_text(encoding="utf-8"))

    code = cli.main(
        ["fit1d", str(folder / "mos2_on_sio2.csv"), "--roi", "365", "425", "--peaks", "2", "--output-dir", str(tmp_path)]
    )
    fitted = sorted(_table(tmp_path / "mos2_on_sio2_peaks.csv"), key=lambda row: float(row["center"]))

    assert code == 0 and len(fitted) == 2

    for row, name in zip(fitted, ("MoS2 E2g", "MoS2 A1g")):
        true = _component(truth, name)

        assert float(row["center"]) == pytest.approx(true["position"], abs=0.05)
        assert float(row["fwhm"]) == pytest.approx(true["fwhm"], rel=0.03)
        assert float(row["height"]) == pytest.approx(true["height"], rel=0.03)


def test_the_pl_example_recovers_the_a_exciton(tmp_path):
    folder = EXAMPLES / "pl_1d"
    truth = json.loads((folder / "hbn_mos2_hbn_on_sio2_truth.json").read_text(encoding="utf-8"))

    code = cli.main(
        ["fit1d", str(folder / "hbn_mos2_hbn_on_sio2.csv"), "--roi", "1.74", "1.96", "--peaks", "1", "--output-dir", str(tmp_path)]
    )
    peaks = tmp_path / "hbn_mos2_hbn_on_sio2_peaks.csv"
    (row,) = _table(peaks)
    true = _component(truth, "A exciton")

    assert code == 0
    assert float(row["center"]) == pytest.approx(true["position"], abs=0.003)
    assert float(row["fwhm"]) == pytest.approx(true["fwhm"], rel=0.08)
    assert _comment(peaks, "# R squared") > 0.99


@pytest.mark.slow
def test_the_map_example_recovers_the_flake(tmp_path):
    folder = EXAMPLES / "raman_map_2d" / "mos2_on_sio2"
    params = json.loads((folder / "mos2_on_sio2_truth.json").read_text(encoding="utf-8"))["parameters"]
    params["axis_range"] = tuple(params["axis_range"])
    truth = make_tmd_map(**params).truth
    flake = truth["flake"].astype(bool)

    code = cli.main(
        [
            "map2d", str(folder), "--roi", "390", "420",
            "--reference-position", "520.7", "--reference-range", "505", "535",
            "--fit-setting", "local_window_multiplier=1.5",
            "--output-dir", str(tmp_path),
        ]
    )
    rows = _table(tmp_path / "mos2_on_sio2_header_fit_map.csv")
    position_errors = []
    width_errors = []

    for row in rows:
        x, y = int(row["x_index"]), int(row["y_index"])

        if row["peak_position"] != "" and flake[y, x]:
            position_errors.append(float(row["peak_position"]) - truth["a1g_position"][y, x])
            width_errors.append(float(row["fwhm"]) / truth["fwhm"][y, x] - 1)

    assert code == 0
    assert len(position_errors) == int(flake.sum())
    assert max(abs(error) for error in position_errors) < 0.15
    assert abs(sum(width_errors) / len(width_errors)) < 0.02
