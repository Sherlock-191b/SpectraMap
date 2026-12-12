# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Heat-map rendering: cell annotations, hiding rules, geometry and labels."""

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from spectramap.visualization import heatmap_renderer as module
from spectramap.visualization.heatmap_renderer import draw_cell_values, render_heatmap

SHAPE = (2, 3)
VALID = "valid"


@pytest.fixture
def axes():
    figure, axes = plt.subplots()
    yield axes
    plt.close(figure)


class FakeMap:
    def __init__(self, values=None, statuses=None, r_squared=None, p_values=None, label="map"):
        self.label = label
        self.values = np.arange(1.0, 7.0).reshape(SHAPE) if values is None else np.asarray(values, dtype=float)
        self.peak_position = self.values
        self.fit_status = np.full(SHAPE, VALID, dtype=object) if statuses is None else np.asarray(statuses, dtype=object)
        self.r_squared = np.full(SHAPE, 0.99) if r_squared is None else np.asarray(r_squared, dtype=float)
        if p_values is not None:
            self.detection_p_value = np.asarray(p_values, dtype=float)
        self.requested = []

    def get_property(self, name):
        self.requested.append(name)
        return self.values


class FakeOrientation:
    def __init__(self, extent=(0.0, 30.0, 20.0, 0.0), flip=False):
        self.extent, self.flip, self.applied = extent, flip, 0

    def display_axes(self, geometry):
        return SimpleNamespace(extent=self.extent, horizontal_name="X", vertical_name="Y")

    def apply(self, array):
        self.applied += 1
        return array[::-1] if self.flip else array


def annotation(**overrides):
    values = dict(visible=False, decimal_places=1, text_size=7, text_weight="bold", text_color_mode="custom", text_color="purple")
    values.update(overrides)
    return SimpleNamespace(**values)


def text_settings():
    return SimpleNamespace(
        title_text="Title", title_alignment="center", title_visible=True, title_size=12, title_color="black", title_weight="bold",
        x_label="x", y_label="y", show_x_axis=True, show_y_axis=True, axis_label_size=10, axis_label_color="black",
        axis_label_weight="normal", tick_label_size=8, tick_label_color="black", tick_label_weight="normal", show_ticks=True,
        show_tick_labels=True)


def plot_settings(**overrides):
    color = SimpleNamespace(automatic_range=True, minimum=None, maximum=None, palette_source="builtin", palette_name="viridis",
                            reverse=False, custom_colors=["red", "blue"], middle_color_position=0.5, no_peak_color="#808080")
    values = dict(
        quantity="peak_position", selected_peak_index=0, color=color, geometry=SimpleNamespace(unit="um"), orientation=FakeOrientation(),
        frame=SimpleNamespace(visible=True, color="black", width=2.0, style="-", opacity=1.0), annotation=annotation(),
        spatial_mode="micron_axes", text=text_settings())
    values.update(overrides)
    return SimpleNamespace(**values)


def dataset(fit_map=None, mask=None, peak_maps=None, size=(3, 2)):
    metadata = SimpleNamespace(size_x=size[0], size_y=size[1])
    return SimpleNamespace(
        spectral_dataset=SimpleNamespace(metadata=metadata), fit_result_map=fit_map or FakeMap(), peak_result_maps=peak_maps,
        masked_pixels=mask)


class TestCellValues:
    def draw(self, axes, values, mask, settings=None, extent=(0.0, 30.0, 0.0, 20.0), limits=(0.0, 10.0)):
        draw_cell_values(axes, np.asarray(values, dtype=float), np.asarray(mask, dtype=bool), settings or annotation(visible=True),
                         limits[0], limits[1], extent)

    def test_nothing_is_drawn_when_annotations_are_off(self, axes):
        self.draw(axes, np.ones(SHAPE), np.zeros(SHAPE), annotation(visible=False))

        assert len(axes.texts) == 0

    def test_each_valid_cell_gets_its_value_at_its_centre(self, axes):
        self.draw(axes, [[1.234, 2.0, 3.0], [4.0, 5.0, 6.0]], np.zeros(SHAPE), annotation(visible=True, decimal_places=2))

        positions = {t.get_text(): t.get_position() for t in axes.texts}
        assert len(axes.texts) == 6
        assert positions["1.23"] == pytest.approx((5.0, 5.0)) and positions["3.00"] == pytest.approx((25.0, 5.0))
        assert positions["4.00"] == pytest.approx((5.0, 15.0)) and positions["6.00"] == pytest.approx((25.0, 15.0))

    def test_masked_and_non_finite_cells_are_skipped(self, axes):
        self.draw(axes, [[1.0, np.nan, 3.0], [np.inf, 5.0, 6.0]], [[False, False, True], [False, False, False]])

        assert sorted(t.get_text() for t in axes.texts) == ["1.0", "5.0", "6.0"]

    def test_font_alignment_and_colour(self, axes):
        self.draw(axes, [[5.0]], [[False]], annotation(visible=True, text_size=9, text_weight="normal", text_color="green"), extent=(0, 1, 0, 1))

        text = axes.texts[0]
        assert (text.get_fontsize(), text.get_fontweight(), text.get_color()) == (9, "normal", "green")
        assert (text.get_ha(), text.get_va(), text.get_clip_on()) == ("center", "center", True)

    def test_automatic_colours_follow_the_cell_value(self, axes):
        self.draw(axes, [[1.0, 9.0]], [[False, False]], annotation(visible=True, text_color_mode="automatic"), extent=(0, 2, 0, 1))

        assert {t.get_text(): t.get_color() for t in axes.texts} == {"1.0": "white", "9.0": "black"}

    def test_a_reversed_vertical_extent_counts_down_from_its_first_value(self, axes):
        self.draw(axes, [[1.0], [2.0]], [[False], [False]], extent=(0.0, 10.0, 20.0, 0.0))

        positions = {t.get_text(): t.get_position() for t in axes.texts}
        assert positions["1.0"][1] == pytest.approx(15.0) and positions["2.0"][1] == pytest.approx(5.0)


class TestRenderBasics:
    def test_the_image_shows_the_values_with_a_colour_scale_from_the_shown_data(self, axes):
        image = render_heatmap(axes, dataset(), plot_settings())

        assert image is not None and image in axes.images
        assert np.ma.getdata(image.get_array()).tolist() == np.arange(1.0, 7.0).reshape(SHAPE).tolist()
        assert (image.norm.vmin, image.norm.vmax) == (1.0, 6.0) and not np.ma.getmaskarray(image.get_array()).any()
        assert tuple(image.get_extent()) == (0.0, 30.0, 20.0, 0.0) and image.get_interpolation() == "nearest"

    def test_the_requested_quantity_is_read_from_the_selected_peak_map(self, axes):
        first, second = FakeMap(label="first"), FakeMap(values=np.arange(10.0, 16.0).reshape(SHAPE), label="second")

        image = render_heatmap(axes, dataset(peak_maps=[first, second]), plot_settings(quantity="fwhm", selected_peak_index=1))

        assert second.requested == ["fwhm"] and first.requested == [] and image.norm.vmin == 10.0

    def test_only_displayed_values_set_the_colour_limits(self, axes):
        statuses = [[VALID, VALID, VALID], [VALID, VALID, "fit_failed"]]

        image = render_heatmap(axes, dataset(FakeMap(statuses=statuses)), plot_settings())

        assert (image.norm.vmin, image.norm.vmax) == (1.0, 5.0)
        assert np.ma.getmaskarray(image.get_array()).tolist() == [[False] * 3, [False, False, True]]

    def test_non_finite_values_are_hidden_even_for_valid_fits(self, axes):
        values = np.arange(1.0, 7.0).reshape(SHAPE)
        values[0, 0] = np.nan

        image = render_heatmap(axes, dataset(FakeMap(values=values)), plot_settings())

        assert bool(np.ma.getmaskarray(image.get_array())[0, 0]) and axes.visibility_summary["shown"] == 5

    def test_the_user_mask_hides_pixels(self, axes):
        mask = [[False, True, False], [False, False, False]]

        image = render_heatmap(axes, dataset(mask=mask), plot_settings())

        assert np.ma.getmaskarray(image.get_array())[0, 1] and axes.visibility_summary["masked"] == 1

    def test_show_valid_only_changes_nothing_because_invalid_fits_are_always_hidden(self, axes):
        statuses = [[VALID, "no_peak", VALID], [VALID, VALID, "fit_failed"]]

        plain = render_heatmap(axes, dataset(FakeMap(statuses=statuses)), plot_settings())
        plain_mask = np.ma.getmaskarray(plain.get_array()).tolist()
        strict = render_heatmap(axes, dataset(FakeMap(statuses=statuses)), plot_settings(show_valid_only=True))

        assert np.ma.getmaskarray(strict.get_array()).tolist() == plain_mask

    def test_manual_colour_limits_are_used(self, axes):
        settings = plot_settings()
        settings.color.automatic_range, settings.color.minimum, settings.color.maximum = False, 0.0, 100.0

        image = render_heatmap(axes, dataset(), settings)

        assert (image.norm.vmin, image.norm.vmax) == (0.0, 100.0)

    def test_the_frame_is_drawn(self, axes):
        render_heatmap(axes, dataset(), plot_settings())

        assert all(s.get_visible() and s.get_linewidth() == 2.0 for s in axes.spines.values())

    def test_cell_values_are_drawn_when_annotations_are_on(self, axes):
        render_heatmap(axes, dataset(), plot_settings(annotation=annotation(visible=True)))

        positions = {t.get_text(): t.get_position() for t in axes.texts}
        assert len(positions) == 6 and positions["1.0"] == pytest.approx((5.0, 5.0)) and positions["6.0"] == pytest.approx((25.0, 15.0))

    def test_a_previous_drawing_is_cleared(self, axes):
        render_heatmap(axes, dataset(), plot_settings())
        render_heatmap(axes, dataset(), plot_settings())

        assert len(axes.images) == 1


class TestHidingRules:
    def test_the_visibility_summary_counts_every_reason(self, axes):
        statuses = [[VALID, VALID, "no_peak"], ["fit_failed", "not_processed", VALID]]
        r_squared = [[0.99, 0.99, 0.99], [0.99, 0.99, 0.5]]

        render_heatmap(axes, dataset(FakeMap(statuses=statuses, r_squared=r_squared), mask=[[0, 1, 0], [0, 0, 0]]),
                       plot_settings(minimum_r_squared=0.9))

        assert axes.visibility_summary == {"total": 6, "shown": 1, "no_peak": 1, "failed": 1, "hidden_by_r_squared": 1,
                                           "hidden_by_confidence": 0, "masked": 1}

    def test_the_r_squared_threshold(self, axes):
        r_squared = [[0.99, 0.5, np.nan], [0.9, 0.95, 0.1]]

        render_heatmap(axes, dataset(FakeMap(r_squared=r_squared)), plot_settings(minimum_r_squared=0.9))

        assert axes.visibility_summary["shown"] == 3 and axes.visibility_summary["hidden_by_r_squared"] == 3

    def test_a_zero_threshold_ignores_r_squared_even_when_missing(self, axes):
        render_heatmap(axes, dataset(FakeMap(r_squared=np.full(SHAPE, np.nan))), plot_settings(minimum_r_squared=0.0))

        assert axes.visibility_summary["shown"] == 6 and axes.visibility_summary["hidden_by_r_squared"] == 0

    def test_the_detection_confidence_limit(self, axes):
        p_values = [[0.001, 0.001, 0.001], [0.9, 0.9, 0.9]]

        render_heatmap(axes, dataset(FakeMap(p_values=p_values)), plot_settings(detection_q_limit=0.05))

        assert axes.visibility_summary["shown"] == 3 and axes.visibility_summary["hidden_by_confidence"] == 3

    def test_r_squared_takes_precedence_in_the_counts(self, axes):
        p_values = [[0.001] * 3, [0.9] * 3]
        r_squared = [[0.99] * 3, [0.5, 0.99, 0.99]]

        render_heatmap(axes, dataset(FakeMap(p_values=p_values, r_squared=r_squared)), plot_settings(detection_q_limit=0.05, minimum_r_squared=0.9))

        assert axes.visibility_summary["hidden_by_r_squared"] == 1 and axes.visibility_summary["hidden_by_confidence"] == 2

    def test_no_limit_or_no_p_values_means_no_confidence_filtering(self, axes):
        render_heatmap(axes, dataset(FakeMap(p_values=np.full(SHAPE, 0.9))), plot_settings(detection_q_limit=None))
        assert axes.visibility_summary["shown"] == 6

        render_heatmap(axes, dataset(FakeMap()), plot_settings(detection_q_limit=0.05))
        assert axes.visibility_summary["shown"] == 6

    def test_missing_p_values_are_hidden_once_a_limit_is_set(self, axes):
        p_values = [[0.001, 0.001, np.nan], [0.001, 0.001, 0.001]]

        render_heatmap(axes, dataset(FakeMap(p_values=p_values)), plot_settings(detection_q_limit=0.05))

        assert axes.visibility_summary["shown"] == 5

    def test_user_masked_pixels_are_not_counted_as_filtered(self, axes):
        r_squared = [[0.1, 0.99, 0.99], [0.99, 0.99, 0.99]]

        render_heatmap(axes, dataset(FakeMap(r_squared=r_squared), mask=[[1, 0, 0], [0, 0, 0]]), plot_settings(minimum_r_squared=0.9))

        assert axes.visibility_summary["hidden_by_r_squared"] == 0 and axes.visibility_summary["masked"] == 1


class TestNothingToShow:
    def everything_hidden(self):
        return dataset(FakeMap(statuses=np.full(SHAPE, "fit_failed", dtype=object)))

    def test_a_notice_replaces_the_map(self, axes):
        assert render_heatmap(axes, self.everything_hidden(), plot_settings()) is None

        assert [t.get_text() for t in axes.texts] == ["No displayable fitted values"]
        assert axes.get_xticks().tolist() == [] and axes.get_yticks().tolist() == [] and len(axes.images) == 0

    def test_the_summary_is_still_available(self, axes):
        render_heatmap(axes, self.everything_hidden(), plot_settings())

        assert axes.visibility_summary["shown"] == 0 and axes.visibility_summary["failed"] == 6

    def test_a_threshold_that_hides_everything(self, axes):
        assert render_heatmap(axes, dataset(), plot_settings(minimum_r_squared=1.0)) is None

    def test_a_stale_map_is_removed(self, axes):
        render_heatmap(axes, dataset(), plot_settings())

        render_heatmap(axes, self.everything_hidden(), plot_settings())

        assert len(axes.images) == 0 and len(axes.texts) == 1


class TestGeometryAndLabels:
    def test_the_box_aspect_follows_the_physical_extent(self, axes):
        render_heatmap(axes, dataset(), plot_settings(orientation=FakeOrientation(extent=(0.0, 40.0, 10.0, 0.0))))

        assert axes.get_box_aspect() == pytest.approx(0.25)

    def test_the_orientation_is_applied_to_values_and_mask_together(self, axes):
        orientation = FakeOrientation(flip=True)
        statuses = [[VALID, VALID, VALID], [VALID, VALID, "fit_failed"]]

        image = render_heatmap(axes, dataset(FakeMap(statuses=statuses)), plot_settings(orientation=orientation))

        assert np.ma.getdata(image.get_array())[0].tolist() == [4.0, 5.0, 6.0]
        assert np.ma.getmaskarray(image.get_array()).tolist() == [[False, False, True], [False] * 3]
        assert orientation.applied == 2

    def test_defaults_come_from_the_dataset_when_the_settings_have_none(self, axes, monkeypatch):
        seen = {}
        geometry = SimpleNamespace(unit="mm")

        def from_metadata(metadata):
            seen["metadata"] = metadata
            return geometry

        monkeypatch.setattr(module, "MapGeometry", SimpleNamespace(from_metadata=from_metadata))
        monkeypatch.setattr(module, "Orientation", lambda: FakeOrientation(extent=(0.0, 6.0, 4.0, 0.0)))

        image = render_heatmap(axes, dataset(), plot_settings(geometry=None, orientation=None))

        assert tuple(image.get_extent()) == (0.0, 6.0, 4.0, 0.0) and seen["metadata"].size_x == 3
        assert axes.get_xlabel() == "X position (mm)"

    def test_the_map_needs_a_positive_size(self, axes):
        with pytest.raises(ValueError, match="Map dimensions must be positive"):
            render_heatmap(axes, dataset(size=(0, 2)), plot_settings())

    def test_position_labels_carry_the_unit(self, axes):
        render_heatmap(axes, dataset(), plot_settings())

        assert (axes.get_xlabel(), axes.get_ylabel()) == ("X position (um)", "Y position (um)")

    def test_no_unit_no_suffix(self, axes):
        render_heatmap(axes, dataset(), plot_settings(geometry=SimpleNamespace(unit="")))

        assert (axes.get_xlabel(), axes.get_ylabel()) == ("X position", "Y position")

    def test_pixel_mode_has_no_labels_or_ticks(self, axes):
        render_heatmap(axes, dataset(), plot_settings(spatial_mode="pixels"))

        assert axes.get_xlabel() == "" and axes.get_ylabel() == ""
        assert axes.get_xticks().tolist() == [] and axes.get_yticks().tolist() == []

    def test_the_title_style_is_applied(self, axes):
        render_heatmap(axes, dataset(), plot_settings())

        assert axes.get_title() == "Title" and axes.title.get_fontsize() == 12
