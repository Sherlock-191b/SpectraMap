# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

import numpy as np

from PySide6.QtWidgets import (
    QSizePolicy,
)
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
)
from matplotlib.figure import Figure

from PySide6.QtCore import (
    Qt,
    Signal,
)

from ..core.one_d_data_models import (
    OneDAnalysisState,
    OneDDataset,
)
from ..visualization.one_d_plot_settings import (
    OneDPlotSettings,
    default_one_d_plot_settings,
)

from .fill_style import (
    VIEW_COMPONENTS,
    FillSettings,
    draw_peak_fill,
    shows_components,
    shows_fit,
)

from .plot_tools import MARKER_GID
from .plot_theme import SEED_COLORS


class OneDPlotCanvas(FigureCanvasQTAgg):
    """Display raw, processed, detected, and fitted 1D data layers."""

    roi_changed = Signal(float, float)

    def __init__(self, parent=None):
        self.figure = Figure(
            figsize=(8, 6),
            facecolor="#FFFFFF",
        )

        self.axes = self.figure.add_subplot(
            111
        )

        super().__init__(
            self.figure
        )

        self.setParent(
            parent
        )

        self.dataset: OneDDataset | None = None

        self.analysis_state: (
            OneDAnalysisState | None
        ) = None

        self.plot_settings = (
            default_one_d_plot_settings()
        )

        self._initial_limits = None

        self._roi_start_line = None

        self._roi_end_line = None

        self._roi_span = None

        self._roi_drag_target = None

        self._roi_drag_start = None

        self._roi_drag_end = None

        self._roi_hovering_boundary = False

        self._roi_drag_target = None

        self._roi_drag_start = None

        self._roi_drag_end = None

        self.view_hook = None

        self.seed_centers = []

        self.roi_enabled = True

        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        self.setMinimumSize(
            640,
            440,
        )

        self.mpl_connect(
            "button_press_event",
            self._on_mouse_press,
        )

        self.mpl_connect(
            "motion_notify_event",
            self._on_mouse_move,
        )

        self.mpl_connect(
            "button_release_event",
            self._on_mouse_release,
        )

        self.clear_plot()

    def clear_plot(self):
        """Remove all artists and restore an empty plot message."""
        self.axes.clear()

        self.axes.set_title(
            "1D Live Plot Area",
            fontweight="bold",
        )

        self.axes.set_xlabel(
            "X"
        )

        self.axes.set_ylabel(
            "Y"
        )

        self.axes.text(
            0.5,
            0.5,
            (
                "Import an X-Y dataset to begin "
                "visualizing data."
            ),
            transform=self.axes.transAxes,
            ha="center",
            va="center",
            color="#666666",
        )

        self.axes.grid(
            False
        )

        self._initial_limits = None

        self.draw_idle()

    def set_dataset(
        self,
        dataset: OneDDataset | None,
    ):
        """Store a dataset and redraw the canvas."""
        self.dataset = dataset

        if dataset is None:
            self.clear_plot()
            return

        if self.analysis_state is None:
            self.analysis_state = OneDAnalysisState(
                dataset=dataset
            )

        else:
            self.analysis_state.dataset = dataset

        self.render()

    def set_analysis_state(
        self,
        state: OneDAnalysisState | None,
        redraw: bool = True,
    ):
        """Store analysis state and optionally redraw the canvas."""
        self.analysis_state = state

        if state is not None:
            self.dataset = state.dataset

        if redraw:
            self.render()

    def set_plot_settings(
        self,
        settings: OneDPlotSettings,
        redraw: bool = True,
    ):
        """Store plot settings and optionally redraw the canvas."""
        self.plot_settings = settings

        if redraw:
            self.render()

    def render(self):
        """Redraw all currently enabled 1D data layers."""
        if self.dataset is None:
            self.clear_plot()
            return

        self.axes.clear()

        self._draw_raw_data()

        self._draw_baseline()

        self._draw_corrected_data()

        self._draw_roi()

        self._draw_detected_peaks()

        self._draw_fill()

        self._draw_fit()

        self._draw_components()

        self._draw_residual()

        self._draw_seed_centers()

        self._apply_plot_style()

        self._initial_limits = (
            self.axes.axis()
        )

        if self.view_hook is not None:
            self.view_hook()

        self.draw_idle()

    def set_seed_centers(
        self,
        centers,
    ):
        """Show seed centers as markers (never exported)."""
        self.seed_centers = [
            float(center)
            for center in centers
        ]

        if self.dataset is not None:
            self.render()

    def _draw_seed_centers(self):
        colors = list(SEED_COLORS)

        for number, center in enumerate(
            self.seed_centers,
            start=1,
        ):
            color = colors[(number - 1) % len(colors)]

            (line,) = self.axes.plot(
                [center, center],
                [0.0, 1.0],
                transform=self.axes.get_xaxis_transform(),
                color=color,
                linestyle="--",
                linewidth=1.5,
                scalex=False,
                scaley=False,
                zorder=9,
            )

            line.set_gid(
                MARKER_GID
            )

            label = self.axes.annotate(
                str(number),
                xy=(center, 1.0),
                xycoords=(
                    "data",
                    "axes fraction",
                ),
                xytext=(0, -2),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=9,
                fontweight="bold",
                color=color,
            )

            label.set_gid(
                MARKER_GID
            )

    def _draw_raw_data(self):
        """Draw the imported raw X-Y dataset."""
        if not self.plot_settings.raw_visible:
            return

        if self.dataset is None:
            return

        x_values = self.dataset.x_values
        y_values = self.dataset.y_values

        plot_type = self.plot_settings.plot_type

        if plot_type == "Line":
            self.axes.plot(
                x_values,
                y_values,
                color=self.plot_settings.line_color,
                linewidth=self.plot_settings.line_width,
                label="Raw Data",
            )

        elif plot_type == "Scatter":
            self.axes.scatter(
                x_values,
                y_values,
                color=self.plot_settings.marker_color,
                s=self.plot_settings.marker_size,
                label="Raw Data",
            )

        elif plot_type == "Line + Scatter":
            self.axes.plot(
                x_values,
                y_values,
                color=self.plot_settings.line_color,
                linewidth=self.plot_settings.line_width,
                label="Raw Data",
            )

            self.axes.scatter(
                x_values,
                y_values,
                color=self.plot_settings.marker_color,
                s=self.plot_settings.marker_size,
            )

    def _draw_baseline(self):
        """Draw the estimated baseline when available."""
        if not self.plot_settings.baseline_visible:
            return

        if self.dataset is None:
            return

        if self.analysis_state is None:
            return

        baseline_result = (
            self.analysis_state.baseline_result
        )

        if baseline_result is None:
            return

        baseline_values = (
            baseline_result.baseline_values
        )

        if baseline_values is None:
            return

        if baseline_values.size != self.dataset.point_count:
            return

        self.axes.plot(
            self.dataset.x_values,
            baseline_values,
            color="#E67E22",
            linestyle="--",
            linewidth=1.5,
            label=(
                f"Baseline "
                f"({baseline_result.method})"
            ),
        )

    def _draw_corrected_data(self):
        """Draw baseline-corrected data when available."""
        if not self.plot_settings.corrected_visible:
            return

        if self.dataset is None:
            return

        if self.analysis_state is None:
            return

        baseline_result = (
            self.analysis_state.baseline_result
        )

        if baseline_result is None:
            return

        corrected_values = (
            baseline_result.corrected_values
        )

        if corrected_values is None:
            return

        if corrected_values.size != self.dataset.point_count:
            return

        self.axes.plot(
            self.dataset.x_values,
            corrected_values,
            color="#1F77B4",
            linewidth=2.2,
            label="Baseline Corrected",
        )

    def _draw_roi(self):
        """Draw selected ROI shading and draggable boundary lines."""
        self._roi_start_line = None

        self._roi_end_line = None

        self._roi_span = None

        if self.dataset is None:
            return

        if not self.plot_settings.roi_visible:
            return

        if self.analysis_state is None:
            return

        bounds = (
            self.analysis_state
            .roi
            .normalized_bounds()
        )

        if bounds is None:
            return

        start, end = bounds

        self._roi_span = self.axes.axvspan(
            start,
            end,
            color="#139AB1",
            alpha=0.16,
            zorder=0,
        )

        self._roi_start_line = self.axes.axvline(
            start,
            color="#1F77B4",
            linewidth=2.2,
            linestyle="--",
            zorder=9,
        )

        self._roi_end_line = self.axes.axvline(
            end,
            color="#1F77B4",
            linewidth=2.2,
            linestyle="--",
            zorder=9,
        )

    def _roi_drag_tolerance(
        self,
    ) -> float:
        """Return a practical drag/hover tolerance in X-axis data units."""
        x_min, x_max = self.axes.get_xlim()

        x_span = abs(
            x_max - x_min
        )

        return max(
            x_span * 0.015,
            1e-12,
        )


    def _nearest_roi_boundary(
        self,
        x_position: float,
    ) -> str | None:
        """Return the nearest draggable ROI boundary near one X position."""
        if self.analysis_state is None:
            return None

        bounds = (
            self.analysis_state
            .roi
            .normalized_bounds()
        )

        if bounds is None:
            return None

        start, end = bounds

        tolerance = self._roi_drag_tolerance()

        start_distance = abs(
            float(x_position) - start
        )

        end_distance = abs(
            float(x_position) - end
        )

        if (
            start_distance > tolerance
            and end_distance > tolerance
        ):
            return None

        if start_distance <= end_distance:
            return "start"

        return "end"


    def _set_roi_artists(
        self,
        start: float,
        end: float,
    ):
        """Move existing ROI lines and selected-region fill without full redraw."""
        left = min(
            float(start),
            float(end),
        )

        right = max(
            float(start),
            float(end),
        )

        if self._roi_start_line is not None:
            self._roi_start_line.set_xdata(
                [left, left]
            )

        if self._roi_end_line is not None:
            self._roi_end_line.set_xdata(
                [right, right]
            )

        if self._roi_span is not None:
            if hasattr(self._roi_span, "set_width"):
                self._roi_span.set_x(left)
                self._roi_span.set_width(right - left)

            else:  # pragma: no cover
                vertices = self._roi_span.get_xy()

                if len(vertices) >= 5:
                    vertices[0, 0] = left
                    vertices[1, 0] = left
                    vertices[2, 0] = right
                    vertices[3, 0] = right
                    vertices[4, 0] = left

                    self._roi_span.set_xy(
                        vertices
                    )

    def _on_mouse_press(
        self,
        event,
    ):
        """Begin ROI boundary drag only when the pointer is near one boundary."""
        if not self.roi_enabled:
            return

        if event.button != 1:
            return

        if event.inaxes is not self.axes:
            return

        if event.xdata is None:
            return

        boundary = self._nearest_roi_boundary(
            event.xdata
        )

        if boundary is None:
            return

        bounds = (
            self.analysis_state
            .roi
            .normalized_bounds()
        )

        self._roi_drag_target = boundary

        self._roi_drag_start = float(
            bounds[0]
        )

        self._roi_drag_end = float(
            bounds[1]
        )

        self.setCursor(
            Qt.CursorShape.SizeHorCursor
        )


    def _on_mouse_move(
        self,
        event,
    ):
        """Update hover cursor or smoothly move the active ROI boundary."""
        if not self.roi_enabled:
            return

        if self._roi_drag_target is None:
            if (
                event.inaxes is self.axes
                and event.xdata is not None
                and self._nearest_roi_boundary(
                    event.xdata
                )
                is not None
            ):
                if not self._roi_hovering_boundary:
                    self.setCursor(
                        Qt.CursorShape.SizeHorCursor
                    )

                    if self._roi_start_line is not None:
                        self._roi_start_line.set_linewidth(
                            2.8
                        )

                    if self._roi_end_line is not None:
                        self._roi_end_line.set_linewidth(
                            2.8
                        )

                    self.draw_idle()

                    self._roi_hovering_boundary = True

            else:
                if self._roi_hovering_boundary:
                    self.unsetCursor()

                    if self._roi_start_line is not None:
                        self._roi_start_line.set_linewidth(
                            2.2
                        )

                    if self._roi_end_line is not None:
                        self._roi_end_line.set_linewidth(
                            2.2
                        )

                    self.draw_idle()

                    self._roi_hovering_boundary = False

            return

        if event.inaxes is not self.axes:
            return

        if event.xdata is None:
            return

        if self.dataset is None:
            return

        x_min, x_max = self.dataset.x_range

        new_position = min(
            max(
                float(event.xdata),
                x_min,
            ),
            x_max,
        )

        if self._roi_drag_target == "start":
            self._roi_drag_start = new_position

        elif self._roi_drag_target == "end":
            self._roi_drag_end = new_position

        start = min(
            self._roi_drag_start,
            self._roi_drag_end,
        )

        end = max(
            self._roi_drag_start,
            self._roi_drag_end,
        )

        self._set_roi_artists(
            start,
            end,
        )

        self.draw_idle()


    def _on_mouse_release(
        self,
        event,
    ):
        """Commit one completed ROI drag after mouse release."""
        if self._roi_drag_target is None:
            return

        start = min(
            self._roi_drag_start,
            self._roi_drag_end,
        )

        end = max(
            self._roi_drag_start,
            self._roi_drag_end,
        )

        self._roi_drag_target = None

        self._roi_drag_start = None

        self._roi_drag_end = None

        self._roi_hovering_boundary = False

        self.unsetCursor()

        self.roi_changed.emit(
            float(start),
            float(end),
        )

    def _draw_detected_peaks(self):
        """Draw detected peak markers and peak labels."""
        if not self.plot_settings.peaks_visible:
            return

        if self.analysis_state is None:
            return

        peaks = (
            self.analysis_state.detected_peaks
        )

        if not peaks:
            return

        x_values = [
            peak.x_position
            for peak in peaks
        ]

        y_values = [
            peak.y_position
            for peak in peaks
        ]

        self.axes.scatter(
            x_values,
            y_values,
            color="#8E48F5",
            marker="x",
            s=55,
            linewidths=1.8,
            label="Detected Peaks",
            zorder=10,
        )

        for number, peak in enumerate(
            peaks,
            start=1,
        ):
            self.axes.annotate(
                f"P{number}",
                (
                    peak.x_position,
                    peak.y_position,
                ),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                color="#8E48F5",
                fontweight="bold",
                fontsize=9,
            )

    def _view(self) -> str:
        """Return the chosen plot view (everything shown if unset)."""
        settings = getattr(self, "fill_settings", None)

        return VIEW_COMPONENTS if settings is None else settings.view

    def set_fill_settings(self, settings: FillSettings):
        """Store the fill-under-peaks settings and redraw."""
        self.fill_settings = settings
        self.render()

    def _draw_fill(self):
        """Fill under the total fit and/or the components (off by default)."""
        settings = getattr(self, "fill_settings", None)

        if settings is None or settings.mode == "Off":
            return

        if self.dataset is None or self.analysis_state is None:
            return

        fit_result = self.analysis_state.fit_result

        if fit_result is None:
            return

        count = self.dataset.point_count

        palette = [
            "#2E86C1",
            "#28B463",
            "#AF7AC5",
            "#CA6F1E",
            "#17A589",
        ]

        components = []

        if self.plot_settings.components_visible:
            components = [
                curve if curve.size == count else None
                for curve in fit_result.component_curves
            ]

        colors = [
            palette[index % len(palette)]
            for index in range(len(components))
        ]

        total = fit_result.total_fitted_curve

        if (
            not self.plot_settings.fit_visible
            or total is None
            or total.size != count
        ):
            total = None

        baseline = getattr(fit_result, "baseline_curve", None)

        if baseline is not None and np.asarray(baseline).size != count:
            baseline = None

        draw_peak_fill(
            self.axes,
            self.dataset.x_values,
            baseline,
            components,
            colors,
            total_curve=total,
            total_color="red",
            settings=settings,
        )

    def _draw_fit(self):
        """Draw the total fitted curve when available."""
        if (
            not self.plot_settings.fit_visible
            or not shows_fit(self._view())
        ):
            return

        if self.dataset is None:
            return

        if self.analysis_state is None:
            return

        fit_result = (
            self.analysis_state.fit_result
        )

        if fit_result is None:
            return

        fitted_curve = (
            fit_result.total_fitted_curve
        )

        if fitted_curve is None:
            return

        if fitted_curve.size != self.dataset.point_count:
            return

        self.axes.plot(
            self.dataset.x_values,
            fitted_curve,
            color="red",
            linewidth=2.0,
            label="Total Fit",
            zorder=8,
        )

    def _draw_components(self):
        """Draw individual fitted peak components when available."""
        if (
            not self.plot_settings.components_visible
            or not shows_components(self._view())
        ):
            return

        if self.dataset is None:
            return

        if self.analysis_state is None:
            return

        fit_result = (
            self.analysis_state.fit_result
        )

        if fit_result is None:
            return

        component_colors = [
            "#2E86C1",
            "#28B463",
            "#AF7AC5",
            "#CA6F1E",
            "#17A589",
        ]

        for index, component in enumerate(
            fit_result.component_curves,
            start=1,
        ):
            if component.size != self.dataset.point_count:
                continue

            color = component_colors[
                (index - 1)
                % len(component_colors)
            ]

            self.axes.plot(
                self.dataset.x_values,
                component,
                color=color,
                linestyle="--",
                linewidth=1.3,
                label=f"Peak {index}",
            )

    def _draw_residual(self):
        """Draw residual values when available."""
        if not self.plot_settings.residual_visible:
            return

        if self.dataset is None:
            return

        if self.analysis_state is None:
            return

        fit_result = (
            self.analysis_state.fit_result
        )

        if fit_result is None:
            return

        residual = fit_result.residual

        if residual is None:
            return

        if residual.size != self.dataset.point_count:
            return

        self.axes.plot(
            self.dataset.x_values,
            residual,
            color="#555555",
            linestyle=":",
            linewidth=1.2,
            label="Residual",
        )

        self.axes.axhline(
            0.0,
            color="red",
            linestyle="--",
            linewidth=0.9,
        )

    def _apply_plot_style(self):
        """Apply title, labels, grid, and legend settings."""
        if self.dataset is None:
            return

        title = self.plot_settings.title.strip()

        if not title:
            title = self.dataset.dataset_name

        x_label = self.plot_settings.x_label.strip()

        if not x_label:
            x_label = self.dataset.x_label

        y_label = self.plot_settings.y_label.strip()

        if not y_label:
            y_label = self.dataset.y_label

        if self.dataset.x_unit:
            x_label = (
                f"{x_label} "
                f"({self.dataset.x_unit})"
            )

        if self.dataset.y_unit:
            y_label = (
                f"{y_label} "
                f"({self.dataset.y_unit})"
            )

        self.axes.set_title(
            title,
            fontweight="bold",
        )

        self.axes.set_xlabel(
            x_label
        )

        self.axes.set_ylabel(
            y_label
        )

        if self.plot_settings.grid_visible:
            self.axes.grid(
                True,
                alpha=0.25,
            )

        else:
            self.axes.grid(
                False
            )

        handles, labels = (
            self.axes.get_legend_handles_labels()
        )

        if (
            self.plot_settings.legend_visible
            and handles
        ):
            self.axes.legend(
                loc="best",
                frameon=False,
            )

    def fit_to_data(self):
        """Restore visible limits to the full raw-data range."""
        if self.dataset is None:
            return

        x_min, x_max = self.dataset.x_range
        y_min, y_max = self.dataset.y_range

        if x_min == x_max:
            x_padding = max(
                abs(x_min) * 0.05,
                1.0,
            )

        else:
            x_padding = (
                (x_max - x_min)
                * 0.03
            )

        if y_min == y_max:
            y_padding = max(
                abs(y_min) * 0.05,
                1.0,
            )

        else:
            y_padding = (
                (y_max - y_min)
                * 0.05
            )

        self.axes.set_xlim(
            x_min - x_padding,
            x_max + x_padding,
        )

        self.axes.set_ylim(
            y_min - y_padding,
            y_max + y_padding,
        )

        self.draw_idle()