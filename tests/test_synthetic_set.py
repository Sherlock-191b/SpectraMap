# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The example data set."""

import json
from pathlib import Path

import numpy as np
import pytest

from spectramap import synthetic_set
from spectramap.synthetic import make_tmd_map
from spectramap.synthetic_set import (
    PL_FOLDERS,
    RAMAN_FOLDERS,
    build_examples,
    write_experimental_placeholders,
    write_synthetic_set,
)
from spectramap.workflows import two_d


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("examples")

    return root, build_examples(root)


def test_the_folders_follow_the_measured_archive():
    assert RAMAN_FOLDERS == (
        "hbn_on_sio2", "hbn_hbn_on_sio2", "mos2_on_pdms", "mos2_on_sio2", "hbn_on_mos2_on_sio2", "hbn_mos2_hbn_on_sio2",
    )
    assert PL_FOLDERS == ("mos2", "wse2", "hbn")


def test_the_synthetic_files_are_written(built):
    root, result = built
    base = root / "synthetic"

    for name in (
        "si_sio2_substrate", "hbn_on_sio2", "mos2_on_sio2", "hbn_on_mos2_on_sio2", "hbn_mos2_hbn_on_sio2",
        "hbn_hbn_on_sio2", "mos2_on_pdms", "pdms_substrate",
    ):
        assert (base / "raman_1d" / f"{name}.csv").exists() and (base / "raman_1d" / f"{name}_truth.json").exists()

    for name in (
        "hbn_on_sio2", "mos2_on_sio2", "hbn_on_mos2_on_sio2", "hbn_mos2_hbn_on_sio2", "wse2_on_sio2", "mos2_on_sio2_nm",
    ):
        assert (base / "pl_1d" / f"{name}.csv").exists()

    assert (base / "README.md").exists() and (base / "raman_map_2d" / "mos2_on_sio2" / "mos2_on_sio2_truth.json").exists()
    assert all(path.exists() for path in result["synthetic"])


def test_the_folders_for_measured_data_are_prepared(built):
    root, result = built

    for sample in RAMAN_FOLDERS:
        folder = root / "experimental" / "raman_1d" / sample
        assert (folder / ".gitkeep").exists() and "[to be filled]" in (folder / "README.md").read_text(encoding="utf-8")

    for sample in PL_FOLDERS:
        folder = root / "experimental" / "pl_1d" / sample
        assert (folder / ".gitkeep").exists() and "[to be filled]" in (folder / "README.md").read_text(encoding="utf-8")

    for kind in ("raman_map_2d", "pl_map_2d"):
        assert (root / "experimental" / kind / "mos2_on_sio2" / "README.md").exists()

    assert (root / "README.md").exists() and root / "README.md" in result["placeholders"]
    assert "experimental/pl_1d/wse2/" in (root / "README.md").read_text(encoding="utf-8")


def test_the_synthetic_map_loads_and_matches_its_truth(built):
    root, _ = built
    folder = root / "synthetic" / "raman_map_2d" / "mos2_on_sio2"

    loaded = two_d.load_map_folder(folder)
    parameters = json.loads((folder / "mos2_on_sio2_truth.json").read_text(encoding="utf-8"))["parameters"]
    regenerated = make_tmd_map(**parameters)

    assert loaded.spectra.shape == (12, 16, 521)
    assert np.allclose(loaded.spectra, regenerated.dataset.spectra, rtol=1e-6, atol=1e-6)


def test_measured_data_and_edited_readmes_are_never_overwritten(tmp_path):
    folder = tmp_path / "experimental" / "raman_1d" / "mos2_on_sio2"
    folder.mkdir(parents=True)
    (folder / "README.md").write_text("my notes", encoding="utf-8")
    (folder / "measurement.csv").write_text("1,2\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("my overview", encoding="utf-8")

    result = build_examples(tmp_path)

    assert (folder / "README.md").read_text(encoding="utf-8") == "my notes"
    assert (folder / "measurement.csv").read_text(encoding="utf-8") == "1,2\n"
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == "my overview"
    assert folder / "README.md" not in result["placeholders"] and tmp_path / "README.md" not in result["placeholders"]
    assert write_experimental_placeholders(tmp_path) == []


def test_the_seed_changes_the_noise_and_the_same_seed_reproduces_it(tmp_path):
    write_synthetic_set(tmp_path / "a", seed=1)
    write_synthetic_set(tmp_path / "b", seed=1)
    write_synthetic_set(tmp_path / "c", seed=2)
    name = Path("synthetic") / "raman_1d" / "mos2_on_sio2.csv"

    assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()
    assert (tmp_path / "a" / name).read_text() != (tmp_path / "c" / name).read_text()


def test_the_committed_examples_can_be_reproduced(tmp_path):
    committed = Path(synthetic_set.__file__).resolve().parents[2] / "examples" / "synthetic"

    if not committed.is_dir():
        pytest.skip("the examples folder has not been generated yet")

    write_synthetic_set(tmp_path)

    for path in sorted(committed.rglob("*")):
        if path.suffix not in (".csv", ".txt", ".json", ".md"):
            continue

        fresh = tmp_path / "synthetic" / path.relative_to(committed)
        assert fresh.exists(), f"not regenerated: {path.name}"

        if path.suffix == ".csv":
            assert np.allclose(np.loadtxt(path, delimiter=",", skiprows=1), np.loadtxt(fresh, delimiter=",", skiprows=1), rtol=1e-6, atol=1e-6)
        elif path.suffix == ".txt" and not path.name.endswith("_header.txt"):
            assert np.allclose(np.loadtxt(path), np.loadtxt(fresh), rtol=1e-6, atol=1e-6)
        else:
            assert path.read_text(encoding="utf-8").replace("\r\n", "\n") == fresh.read_text(encoding="utf-8").replace("\r\n", "\n")
