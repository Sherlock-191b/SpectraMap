# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""The fitted-map canvas: rendering, view changes, mouse interaction and pixel selections."""

from types import SimpleNamespace

import numpy as np
import pytest

from spectramap.core.data_models import PixelSelection
from spectramap.core.map_geometry import Orientation
from spectramap.gui import heatmap_canvas as module
from spectramap.gui.heatmap_canvas import HeatmapCanvas

pytestmark = pytest.mark.gui

SHAPE = (2, 3)
ARTIST = object()


def record(signal):
    received = []
    signal.connect(lambda *args: received.append(args))
    return received


def full(value):
    return np.full(SHAPE, value, dtype=float)


def make_fit_map(**overrides):
    values = dict(
        peak_position=full(5.0), peak_amplitude=full(2.0), peak_intensity=full(3.0), fwhm=full(1.5),
        peak_area=full(4.0), fit_residual=full(0.1), r_squared=full(0.99), baseline=full(1.0),
        baseline_slope=full(0.0), baseline_curvature=full(0.0), detected_peak_position=full(5.1),
        initial_fwhm=full(1.2), fit_minimum=full(0.0), fit_maximum=full(10.0),
        fit_status=np.full(SHAPE, "valid", dtype=object), fitted_curves=np.full(SHAPE + (4,), 2.0),
        error_message=np.full(SHAPE, "", dtype=object), fit_source=np.full(SHAPE, "batch_refit", dtype=object),
    )
    values.update(overrides)

    return SimpleNamespace(**values)


def make_dataset(fit_map=None, peak_maps=None, masked=None, x_unit="cm-1", data_unit="counts"):
    metadata = SimpleNamespace(
        size_x=3, size_y=2, size_graph=4, scan_width=3.0, scan_height=2.0, scan_origin_x=0.0,
        scan_origin_y=2.0, scan_origin_z=0.0, scan_unit="um", x_axis_unit=x_unit, data_unit=data_unit,
    )
    spectra = np.arange(24, dtype=float).reshape(2, 3, 4)

    return SimpleNamespace(
        spectral_dataset=SimpleNamespace(metadata=metadata, spectra=spectra),
        fit_result_map=fit_map or make_fit_map(),
        peak_result_maps=peak_maps or [],
        masked_pixels=masked,
    )


def make_settings(quantity="peak_position", colorbar=True, scalebar=True, selected=0):
    return SimpleNamespace(
        colorbar=SimpleNamespace(visible=colorbar), scalebar=SimpleNamespace(visible=scalebar),
        quantity=quantity, selected_peak_index=selected,
    )


@pytest.fixture
def calls(monkeypatch):
    state = SimpleNamespace(renders=[], colorbars=[], removed_colorbars=[], scalebars=[], removed_scalebars=[], artist=ARTIST)

    def render(axes, dataset, settings):
        state.renders.append((axes, dataset, settings))
        axes.visibility_summary = {"shown": 6}

        return state.artist

    monkeypatch.setattr(module, "render_heatmap", render)
    monkeypatch.setattr(module, "create_colorbar", lambda **kwargs: state.colorbars.append(kwargs) or "colorbar")
    monkeypatch.setattr(module, "remove_colorbar", lambda colorbar: state.removed_colorbars.append(colorbar))
    monkeypatch.setattr(module, "draw_scalebar", lambda *args: state.scalebars.append(args))
    monkeypatch.setattr(module, "remove_scalebar", lambda axes: state.removed_scalebars.append(axes))

    return state


@pytest.fixture
def build(qtbot, calls):
    def make(dataset=None, settings=None):
        canvas = HeatmapCanvas(dataset or make_dataset(), settings or make_settings())
        qtbot.addWidget(canvas)

        return canvas

    return make


def event(canvas, x=None, y=None, button=1, inaxes=True, dblclick=False, pixel_x=0, pixel_y=0):
    return SimpleNamespace(
        inaxes=canvas.axes if inaxes else None, xdata=x, ydata=y, button=button, dblclick=dblclick, x=pixel_x, y=pixel_y,
    )


class TestRender:
    def test_construction_renders_once_and_publishes_the_view_settings(self, build, calls):
        settings = make_settings()
        canvas = build(settings=settings)

        assert len(calls.renders) == 1 and canvas.image_artist is ARTIST
        assert settings.orientation is canvas.orientation and settings.geometry is canvas.geometry
        assert (canvas.geometry.size_x, canvas.geometry.size_y, canvas.geometry.pitch_x) == (3, 2, 1.0)
        assert canvas.orientation.is_identity

    def test_the_colour_bar_gets_the_quantity_and_its_unit(self, build, calls):
        canvas = build()

        (kwargs,) = calls.colorbars
        assert kwargs["figure"] is canvas.figure and kwargs["axes"] is canvas.axes and kwargs["image_artist"] is ARTIST
        assert kwargs["quantity_name"] == "peak_position" and kwargs["quantity_unit"] == "cm-1"
        assert canvas.colorbar == "colorbar"

    def test_the_scale_bar_is_drawn_from_the_header(self, build, calls):
        dataset = make_dataset()
        settings = make_settings()

        build(dataset, settings)

        assert calls.scalebars == [(calls.renders[0][0], dataset.spectral_dataset.metadata, settings.scalebar)]

    def test_hidden_decorations_are_not_drawn(self, build, calls):
        build(settings=make_settings(colorbar=False, scalebar=False))

        assert calls.colorbars == [] and calls.scalebars == []

    def test_nothing_is_decorated_when_nothing_was_rendered(self, build, calls):
        calls.artist = None

        build()

        assert calls.colorbars == [] and calls.scalebars == []

    def test_rendering_again_removes_the_previous_decorations(self, build, calls):
        canvas = build()

        canvas.render()

        assert calls.removed_colorbars == ["colorbar"] and len(calls.removed_scalebars) == 2 and len(calls.colorbars) == 2

    def test_the_visibility_summary_is_stored_and_announced(self, build):
        canvas = build()
        received = record(canvas.visibility_changed)

        canvas.render()

        assert canvas.visibility_summary == {"shown": 6} and received == [({"shown": 6},)]

    def test_a_renderer_without_a_summary_gives_an_empty_one(self, build, monkeypatch):
        canvas = build()
        monkeypatch.setattr(module, "render_heatmap", lambda axes, dataset, settings: ARTIST)
        del canvas.axes.visibility_summary

        canvas.render()

        assert canvas.visibility_summary == {}


class TestDeferredRender:
    def test_repeated_requests_are_merged_into_one_render(self, build, calls):
        canvas = build()

        canvas.request_render()
        canvas.request_render()
        canvas.flush_pending_render()

        assert len(calls.renders) == 2 and not canvas._render_timer.isActive()

    def test_flushing_without_a_request_does_nothing(self, build, calls):
        canvas = build()

        canvas.flush_pending_render()

        assert len(calls.renders) == 1

    def test_a_request_is_rendered_by_the_timer(self, build, calls, qtbot):
        canvas = build()

        canvas.request_render()

        qtbot.waitUntil(lambda: len(calls.renders) == 2, timeout=2000)


class TestUnits:
    @pytest.mark.parametrize("quantity, expected", [
        ("peak_position", "cm-1"),
        ("fwhm", "cm-1"),
        ("peak_amplitude", "counts"),
        ("peak_intensity", "counts"),
        ("fit_residual", "counts"),
        ("peak_area", "counts \u00d7 cm-1"),
        ("r_squared", "arb. units"),
    ])
    def test_the_unit_depends_on_the_mapped_quantity(self, build, quantity, expected):
        assert build()._quantity_unit(quantity) == expected

    @pytest.mark.parametrize("quantity, expected", [
        ("peak_position", "arb. units"),
        ("peak_amplitude", "arb. units"),
        ("peak_area", "arb. units"),
    ])
    def test_missing_units_become_arbitrary_units(self, build, quantity, expected):
        canvas = build(make_dataset(x_unit="  ", data_unit=""))

        assert canvas._quantity_unit(quantity) == expected

    def test_an_area_needs_both_units(self, build):
        assert build(make_dataset(data_unit=""))._quantity_unit("peak_area") == "arb. units"


class TestSelectedMap:
    def test_the_single_peak_map_is_used_without_peak_maps(self, build):
        dataset = make_dataset()

        assert build(dataset).get_selected_fit_result_map() is dataset.fit_result_map

    @pytest.mark.parametrize("selected, expected", [(1, 1), (0, 0), (-3, 0), (9, 1)])
    def test_the_selected_peak_chooses_the_map_within_range(self, build, selected, expected):
        maps = [make_fit_map(), make_fit_map()]

        canvas = build(make_dataset(peak_maps=maps), make_settings(selected=selected))

        assert canvas.get_selected_fit_result_map() is maps[expected]


class TestMasks:
    def test_without_masks_nothing_is_masked(self, build):
        assert build().is_pixel_masked(0, 0) is False

    def test_a_mask_marks_its_pixels(self, build):
        masked = np.zeros(SHAPE, dtype=bool)
        masked[0, 1] = True
        canvas = build(make_dataset(masked=masked))

        assert canvas.is_pixel_masked(0, 1) is True and canvas.is_pixel_masked(1, 1) is False

    @pytest.mark.parametrize("masked", [np.zeros((1, 1), dtype=bool), 5])
    def test_unusable_masks_mark_nothing(self, build, masked):
        assert build(make_dataset(masked=masked)).is_pixel_masked(1, 2) is False


class TestZoomPanAndView:
    def test_scrolling_up_zooms_in_around_the_cursor(self, build):
        canvas = build()
        canvas.axes.set_xlim(0.0, 3.0)
        canvas.axes.set_ylim(0.0, 2.0)

        canvas.zoom_at_cursor(event(canvas, 1.0, 1.0, button="up"))

        assert canvas.axes.get_xlim() == pytest.approx((1 - 1 / 1.2, 1 + 2 / 1.2))
        assert canvas.axes.get_ylim() == pytest.approx((1 - 1 / 1.2, 1 + 1 / 1.2))

    def test_scrolling_down_zooms_out(self, build):
        canvas = build()
        canvas.axes.set_xlim(0.0, 3.0)
        canvas.axes.set_ylim(0.0, 2.0)

        canvas.zoom_at_cursor(event(canvas, 1.0, 1.0, button="down"))

        assert canvas.axes.get_xlim() == pytest.approx((-0.2, 3.4)) and canvas.axes.get_ylim() == pytest.approx((-0.2, 2.2))

    @pytest.mark.parametrize("kwargs", [dict(inaxes=False, x=1.0, y=1.0), dict(x=None, y=1.0), dict(x=1.0, y=None)])
    def test_scrolling_outside_the_map_changes_nothing(self, build, kwargs):
        canvas = build()
        canvas.axes.set_xlim(0.0, 3.0)

        canvas.zoom_at_cursor(event(canvas, button="up", **kwargs))

        assert canvas.axes.get_xlim() == (0.0, 3.0)

    def test_dragging_pans_the_map_once_the_threshold_is_passed(self, build):
        canvas = build()
        canvas.axes.set_xlim(0.0, 3.0)
        canvas.axes.set_ylim(0.0, 2.0)

        canvas._on_press(event(canvas, 2.0, 1.0, pixel_x=100, pixel_y=100))
        canvas.pan_map(event(canvas, 1.9, 1.0, pixel_x=103, pixel_y=100))

        assert canvas.axes.get_xlim() == (0.0, 3.0) and canvas._drag_started is False

        canvas.pan_map(event(canvas, 1.5, 1.0, pixel_x=120, pixel_y=100))

        assert canvas.axes.get_xlim() == pytest.approx((0.5, 3.5)) and canvas.axes.get_ylim() == pytest.approx((0.0, 2.0))
        assert canvas._drag_started is True

        canvas._on_release(event(canvas, 1.5, 1.0))

        assert canvas._press_event is None and canvas._drag_started is False

    def test_moving_without_a_press_or_outside_the_map_does_nothing(self, build):
        canvas = build()
        canvas.axes.set_xlim(0.0, 3.0)

        canvas.pan_map(event(canvas, 1.0, 1.0, pixel_x=50))
        canvas._on_press(event(canvas, 2.0, 1.0, pixel_x=100))
        canvas.pan_map(event(canvas, None, None, pixel_x=200))
        canvas.pan_map(event(canvas, 1.0, 1.0, inaxes=False, pixel_x=200))

        assert canvas.axes.get_xlim() == (0.0, 3.0)

    def test_other_buttons_do_not_end_a_drag(self, build):
        canvas = build()
        canvas._on_press(event(canvas, 2.0, 1.0))

        canvas._on_release(event(canvas, 2.0, 1.0, button=3))

        assert canvas._press_event is not None

    def test_the_full_view_can_be_restored(self, build):
        canvas = build()
        canvas.axes.set_xlim(0.2, 0.4)

        canvas.fit_to_window()

        assert canvas.axes.get_xlim() == (0.0, 1.0)

        canvas.axes.set_xlim(0.2, 0.4)
        canvas.reset_view()

        assert canvas.axes.get_xlim() == (0.0, 1.0)

    def test_restoring_the_view_without_a_rendered_map_does_nothing(self, build):
        canvas = build()
        canvas._initial_limits = None
        canvas.axes.set_xlim(0.2, 0.4)

        canvas.fit_to_window()

        assert canvas.axes.get_xlim() == (0.2, 0.4)


class TestOrientation:
    def test_every_orientation_change_renders_again(self, build, calls):
        canvas = build()

        canvas.rotate_clockwise()
        assert canvas.orientation == Orientation(1, False)

        canvas.flip_horizontally()
        assert canvas.orientation.mirrored is True

        canvas.flip_vertically()
        canvas.reset_orientation()

        assert canvas.orientation.is_identity and len(calls.renders) == 5


class TestPixelLookup:
    @pytest.mark.parametrize("x, y, pixel", [(0.5, 1.5, (0, 0)), (2.5, 1.5, (0, 2)), (2.5, 0.5, (1, 2)), (3.0, 0.0, (1, 2)), (0.0, 2.0, (0, 0))])
    def test_a_point_on_the_map_gives_its_row_and_column(self, build, x, y, pixel):
        canvas = build()

        assert canvas.get_pixel_from_event(event(canvas, x, y)) == pixel

    @pytest.mark.parametrize("kwargs", [dict(inaxes=False, x=1.0, y=1.0), dict(x=None, y=1.0), dict(x=1.0, y=None), dict(x=3.5, y=1.0), dict(x=1.0, y=2.5), dict(x=-0.1, y=1.0)])
    def test_other_points_give_nothing(self, build, kwargs):
        canvas = build()

        assert canvas.get_pixel_from_event(event(canvas, **kwargs)) is None

    @pytest.mark.parametrize("operations", [
        [],
        ["rotate_clockwise"],
        ["flip_horizontally"],
        ["flip_vertically"],
        ["rotate_clockwise", "rotate_clockwise"],
        ["rotate_clockwise", "flip_horizontally"],
        ["flip_vertically", "rotate_clockwise", "rotate_clockwise", "rotate_clockwise"],
    ])
    def test_every_pixel_centre_is_found_again_in_any_orientation(self, build, operations):
        canvas = build()

        for name in operations:
            getattr(canvas, name)()

        for row in range(2):
            for column in range(3):
                x_value, y_value = canvas.geometry.pixel_center(row, column)
                horizontal, vertical = (y_value, x_value) if canvas.orientation.swaps_axes() else (x_value, y_value)

                assert canvas.get_pixel_from_event(event(canvas, horizontal, vertical)) == (row, column)


class TestMouseButtons:
    def test_a_right_click_on_a_pixel_requests_its_context_menu(self, build):
        canvas = build()
        received = record(canvas.pixel_context_menu_requested)

        canvas._on_press(event(canvas, 2.5, 0.5, button=3))
        canvas._on_press(event(canvas, 3.5, 0.5, button=3))

        assert received == [(1, 2)]

    def test_a_double_click_selects_the_pixel(self, build):
        canvas = build()
        received = record(canvas.pixel_selected)

        canvas._on_press(event(canvas, 2.5, 1.5, dblclick=True))
        canvas._on_press(event(canvas, 3.5, 1.5, dblclick=True))

        assert len(received) == 1
        selection = received[0][0]
        assert isinstance(selection, PixelSelection) and (selection.row_index, selection.column_index) == (0, 2)

    def test_a_single_press_starts_a_drag_and_other_buttons_or_places_do_nothing(self, build):
        canvas = build()
        received = record(canvas.pixel_selected)

        canvas._on_press(event(canvas, 2.5, 1.5, button=2))
        canvas._on_press(event(canvas, 2.5, 1.5, inaxes=False))

        assert canvas._press_event is None and received == []

        canvas._on_press(event(canvas, 2.5, 1.5))

        assert canvas._press_event is not None and received == []


class TestFittedCurveAndResidual:
    def test_a_stored_curve_is_returned_as_a_copy(self):
        fit_map = make_fit_map()

        curve = HeatmapCanvas._copy_fitted_curve(fit_map, 1, 2, 4)
        curve[0] = 99.0

        assert fit_map.fitted_curves[1, 2, 0] == 2.0 and curve.tolist() == [99.0, 2.0, 2.0, 2.0]

    @pytest.mark.parametrize("fit_map, length", [
        (make_fit_map(fitted_curves=None), 4),
        (make_fit_map(), 5),
        (make_fit_map(fitted_curves=np.full(SHAPE + (4,), np.nan)), 4),
    ])
    def test_missing_or_unusable_curves_give_nothing(self, fit_map, length):
        assert HeatmapCanvas._copy_fitted_curve(fit_map, 0, 0, length) is None

    def test_the_residual_exists_only_where_both_values_do(self):
        raw = np.array([1.0, 2.0, np.nan, 4.0])
        fitted = np.array([0.5, np.nan, 3.0, 3.0])

        residual = HeatmapCanvas._calculate_residual(raw, fitted)

        assert residual[0] == 0.5 and residual[3] == 1.0 and np.isnan(residual[1]) and np.isnan(residual[2])

    @pytest.mark.parametrize("fitted", [None, np.array([np.nan, np.nan])])
    def test_no_fit_means_no_residual(self, fitted):
        assert HeatmapCanvas._calculate_residual(np.array([1.0, 2.0]), fitted) is None


class TestNumberConversion:
    @pytest.mark.parametrize("value, expected", [(None, None), ("abc", None), (np.nan, None), (np.inf, None), ("3.5", 3.5), (2, 2.0)])
    def test_finite_or_none(self, value, expected):
        assert HeatmapCanvas._finite_or_none(value) == expected

    def test_optional_map_values(self):
        fit_map = SimpleNamespace(error=np.array([[0.5, np.nan]]))

        assert HeatmapCanvas._optional_map_value(fit_map, "error", 0, 0) == 0.5
        assert HeatmapCanvas._optional_map_value(fit_map, "error", 0, 1) is None
        assert HeatmapCanvas._optional_map_value(fit_map, "error", 5, 5) is None
        assert HeatmapCanvas._optional_map_value(fit_map, "missing", 0, 0) is None
        assert HeatmapCanvas._optional_map_value(SimpleNamespace(error=7), "error", 0, 0) is None


class TestPixelSelection:
    def test_the_selection_collects_everything_known_about_the_pixel(self, build):
        fit_map = make_fit_map(peak_position=full(5.0), fwhm=full(np.nan))
        fit_map.peak_position[1, 2] = 7.5
        canvas = build(make_dataset(fit_map))

        selection = canvas.get_pixel_selection(1, 2)

        assert (selection.row_index, selection.column_index) == (1, 2)
        assert (selection.x_position, selection.y_position) == (2.5, 0.5)
        assert selection.raw_spectrum.tolist() == [20.0, 21.0, 22.0, 23.0]
        assert selection.fitted_spectrum.tolist() == [2.0] * 4
        assert selection.residual.tolist() == [18.0, 19.0, 20.0, 21.0]
        result = selection.fit_result
        assert result.peak_position == 7.5 and result.fwhm is None and result.baseline == 1.0
        assert result.fit_status == "valid" and result.error_message == "" and result.fit_source == "batch_refit"

    def test_the_raw_spectrum_is_a_copy(self, build):
        dataset = make_dataset()
        canvas = build(dataset)

        canvas.get_pixel_selection(0, 0).raw_spectrum[0] = -1.0

        assert dataset.spectral_dataset.spectra[0, 0, 0] == 0.0

    def test_without_stored_curves_there_is_no_fitted_spectrum_or_residual(self, build):
        selection = build(make_dataset(make_fit_map(fitted_curves=None))).get_pixel_selection(0, 0)

        assert selection.fitted_spectrum is None and selection.residual is None

    def test_missing_message_and_source_arrays_get_defaults(self, build):
        selection = build(make_dataset(make_fit_map(error_message=None, fit_source=None))).get_pixel_selection(0, 0)

        assert selection.fit_result.error_message is None and selection.fit_result.fit_source == "automatic"

    def test_too_small_message_and_source_arrays_get_defaults(self, build):
        fit_map = make_fit_map(error_message=np.array([["x"]], dtype=object), fit_source=np.array([["batch_refit"]], dtype=object))

        result = build(make_dataset(fit_map)).get_pixel_selection(1, 2).fit_result

        assert result.error_message is None and result.fit_source == "automatic"

    def test_optional_uncertainties_are_included_when_the_map_has_them(self, build):
        fit_map = make_fit_map(peak_position_error=full(0.2), fwhm_error=full(np.nan))

        result = build(make_dataset(fit_map)).get_pixel_selection(0, 0).fit_result

        assert result.peak_position_error == 0.2 and result.fwhm_error is None and result.peak_amplitude_error is None

    def test_the_selected_peak_decides_which_map_is_used(self, build):
        first, second = make_fit_map(peak_position=full(1.0)), make_fit_map(peak_position=full(2.0))

        canvas = build(make_dataset(peak_maps=[first, second]), make_settings(selected=1))

        assert canvas.get_pixel_selection(0, 0).fit_result.peak_position == 2.0
