# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Heat-map figures without the graphical interface."""

import os
import subprocess
import sys
from pathlib import Path

import matplotlib.text
import pytest
from matplotlib.figure import Figure

import spectramap
from spectramap.export.figure_saver import save_figure
from spectramap.synthetic import make_tmd_map
from spectramap.visualization import map_figure
from spectramap.visualization.plot_settings import default_plot_settings
from spectramap.workflows import two_d


@pytest.fixture(scope="module")
def application():
    synthetic = make_tmd_map(8, 6, seed=2, drift_amplitude=1.0)

    return two_d.fit_map(synthetic.dataset, (390.0, 420.0), peak_positions=[404.5])


def texts(figure):
    return [item.get_text() for item in figure.findobj(matplotlib.text.Text)]


def test_the_default_figure_has_a_map_a_colour_bar_a_title_and_a_heading(application):
    figure = map_figure.make_heatmap_figure(application)

    assert isinstance(figure, Figure) and len(figure.axes) == 2
    assert "Peak position" in texts(figure) and "Peak position (1/cm)" in texts(figure)


def test_another_quantity_changes_title_and_heading(application):
    assert "FWHM (1/cm)" in texts(map_figure.make_heatmap_figure(application, "fwhm"))


def test_a_dimensionless_quantity_has_no_unit_in_its_heading(application):
    names = texts(map_figure.make_heatmap_figure(application, "r_squared"))

    assert "R\u00b2" in names and "R\u00b2 (arb. units)" not in names


def test_settings_that_are_passed_in_are_used_as_they_are(application):
    settings = default_plot_settings()
    settings.colorbar.visible = False
    settings.text.title_text = "Mine"

    figure = map_figure.make_heatmap_figure(application, "fwhm", settings=settings)

    assert len(figure.axes) == 1 and "Mine" in texts(figure)
    assert settings.quantity == "fwhm" and settings.selected_peak_index == 0


def test_a_scale_bar_is_drawn_when_requested(application, monkeypatch):
    calls = []
    monkeypatch.setattr(map_figure, "draw_scalebar", lambda *args: calls.append(args))
    settings = default_plot_settings()
    settings.scalebar.visible = True

    map_figure.make_heatmap_figure(application, settings=settings)

    assert len(calls) == 1


def test_nothing_is_decorated_when_no_value_can_be_shown(application, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("must not be drawn")

    monkeypatch.setattr(map_figure, "render_heatmap", lambda axes, dataset, settings: None)
    monkeypatch.setattr(map_figure, "create_colorbar", forbidden)
    monkeypatch.setattr(map_figure, "draw_scalebar", forbidden)
    settings = default_plot_settings()
    settings.scalebar.visible = True

    figure = map_figure.make_heatmap_figure(application, settings=settings)

    assert len(figure.axes) == 1


def test_the_quantity_and_the_peak_reach_the_renderer(application, monkeypatch):
    seen = {}

    def render(axes, dataset, settings):
        seen.update(quantity=settings.quantity, index=settings.selected_peak_index)

    monkeypatch.setattr(map_figure, "render_heatmap", render)

    map_figure.make_heatmap_figure(application, "peak_area", peak_index=1)

    assert seen == {"quantity": "peak_area", "index": 1}


def test_the_figure_saves_as_a_png(application, tmp_path):
    path = save_figure(map_figure.make_heatmap_figure(application), tmp_path / "map.png", 100)

    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_figure_modules_import_without_qt():
    source_root = Path(spectramap.__file__).resolve().parents[1]
    code = (
        "import sys; import spectramap.visualization.map_figure; import spectramap.visualization.quantity_labels; "
        "sys.exit(1 if any(name.startswith('PySide6') for name in sys.modules) else 0)"
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        env=dict(os.environ, PYTHONPATH=str(source_root)),
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
