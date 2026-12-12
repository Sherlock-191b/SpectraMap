# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

from __future__ import annotations


import numpy as np


from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
)
from matplotlib.figure import Figure
from ..analysis.fitting_models import evaluate_baseline
from .fill_style import draw_peak_fill, shows_fit

class PixelPlotCanvas(FigureCanvasQTAgg):
    """Display ROI, selected-peak zoom, and residual for one pixel."""


    def __init__(
        self,
        spectral_axis,
        pixel_selection=None,
        parent=None,
    ):
        self.figure = Figure(
            figsize=(9, 10),
            layout="tight",
        )

        self.axes = self.figure.subplots(
            3,
            1,
            sharex=False,
            gridspec_kw={
                "height_ratios": [
                    3,
                    3,
                    2,
                ],
            },
        )

        super().__init__(
            self.figure
        )

        self.setParent(
            parent
        )

        self.spectral_axis = np.asarray(
            spectral_axis,
            dtype=float,
        ).reshape(-1)

        self.pixel_selection = None
        self.roi_bounds = None

        self.raw_artist = None
        self.fit_artist = None
        self.residual_artist = None

        if pixel_selection is not None:
            self.plot_pixel(
                pixel_selection
            )


    def plot_pixel(
        self,
        pixel_selection,
    ):
        """Draw the ROI fit, ±3 FWHM zoom, and ROI residual."""
        self.clear_plot()

        self.pixel_selection = (
            pixel_selection
        )

        x_values = self.spectral_axis

        raw_values = np.asarray(
            pixel_selection.raw_spectrum,
            dtype=float,
        ).reshape(-1)

        fitted_values = self._normalise_optional_array(
            pixel_selection.fitted_spectrum,
            x_values.size,
        )

        residual_values = self._normalise_optional_array(
            pixel_selection.residual,
            x_values.size,
        )

        fit_result = (
            pixel_selection.fit_result
        )

        if x_values.size != raw_values.size:
            raise ValueError(
                "The spectral axis and raw spectrum "
                "must have the same length."
            )

        roi_mask = self._roi_mask(
            x_values,
            fit_result,
            fitted_values,
        )

        self._draw_roi_panel(
            x_values,
            raw_values,
            fitted_values,
            roi_mask,
        )

        self._draw_zoom_panel(
            x_values,
            raw_values,
            fitted_values,
            fit_result,
        )

        self._draw_residual_panel(
            x_values,
            residual_values,
            roi_mask,
        )

        self.draw_idle()


    @staticmethod
    def _normalise_optional_array(
        values,
        expected_size: int,
    ) -> np.ndarray | None:
        """Return a correctly sized optional float array."""
        if values is None:
            return None

        array = np.asarray(
            values,
            dtype=float,
        ).reshape(-1)

        if array.size != expected_size:
            return None

        return array


    def _roi_mask(
        self,
        x_values: np.ndarray,
        fit_result,
        fitted_values: np.ndarray | None,
    ) -> np.ndarray:
        """Return the Window 1 ROI mask represented by stored fitted data."""
        if fitted_values is not None:
            fitted_mask = np.isfinite(
                fitted_values
            )

            if np.count_nonzero(
                fitted_mask
            ) >= 2:
                return fitted_mask

        fit_minimum = (
            fit_result.fit_minimum
        )

        fit_maximum = (
            fit_result.fit_maximum
        )

        if (
            fit_minimum is not None
            and fit_maximum is not None
            and np.isfinite(fit_minimum)
            and np.isfinite(fit_maximum)
        ):
            lower = min(
                float(fit_minimum),
                float(fit_maximum),
            )

            upper = max(
                float(fit_minimum),
                float(fit_maximum),
            )

            mask = (
                (x_values >= lower)
                & (x_values <= upper)
            )

            if np.count_nonzero(mask) >= 2:
                return mask

        if self.roi_bounds is not None:
            lower, upper = sorted(self.roi_bounds)
            roi_mask = (
                (x_values >= lower)
                & (x_values <= upper)
            )

            if np.count_nonzero(roi_mask) >= 2:
                return roi_mask

        return np.ones(
            x_values.shape,
            dtype=bool,
        )


    def _draw_roi_panel(
        self,
        x_values: np.ndarray,
        raw_values: np.ndarray,
        fitted_values: np.ndarray | None,
        roi_mask: np.ndarray,
    ):
        """Draw Window 1 ROI raw points and the selected-peak model."""
        if np.count_nonzero(
            roi_mask
        ) < 2:
            roi_mask = np.ones(
                x_values.shape,
                dtype=bool,
            )

        self.raw_artist = self.plot_raw_spectrum(
            x_values[roi_mask],
            raw_values[roi_mask],
            axes_index=0,
        )

        if fitted_values is not None and self._fit_visible():
            self.fit_artist = self.plot_fitted_curve(
                x_values[roi_mask],
                fitted_values[roi_mask],
                axes_index=0,
            )

            self._draw_single_peak_fill(
                0,
                x_values[roi_mask],
                fitted_values[roi_mask],
            )

        roi_x = x_values[roi_mask]

        self.axes[0].set_xlim(
            float(np.min(roi_x)),
            float(np.max(roi_x)),
        )

        self._style_axis(
            axes_index=0,
            title="ROI Fitted Spectrum",
            show_legend=True,
        )


    def _draw_zoom_panel(
        self,
        x_values: np.ndarray,
        raw_values: np.ndarray,
        fitted_values: np.ndarray | None,
        fit_result,
    ):
        """Draw selected peak at fitted center ± 3 times FWHM."""
        if (
            fitted_values is None
            or fit_result.peak_position is None
            or fit_result.fwhm is None
        ):
            self._show_zoomed_spectrum_message()
            return

        peak_position = float(
            fit_result.peak_position
        )

        fwhm = float(
            fit_result.fwhm
        )

        if (
            not np.isfinite(peak_position)
            or not np.isfinite(fwhm)
            or fwhm <= 0.0
        ):
            self._show_zoomed_spectrum_message()
            return

        x_min = (
            peak_position
            - 3.0 * fwhm
        )

        x_max = (
            peak_position
            + 3.0 * fwhm
        )

        zoom_mask = (
            (x_values >= x_min)
            & (x_values <= x_max)
        )

        if np.count_nonzero(
            zoom_mask
        ) < 2:
            self._show_zoomed_spectrum_message()
            return

        fit_zoom_mask = (
            zoom_mask
            & np.isfinite(fitted_values)
        )

        if np.count_nonzero(
            fit_zoom_mask
        ) < 2:
            self._show_zoomed_spectrum_message()
            return

        self.plot_raw_spectrum(
            x_values[zoom_mask],
            raw_values[zoom_mask],
            axes_index=1,
        )

        if self._fit_visible():
            self.plot_fitted_curve(
                x_values[fit_zoom_mask],
                fitted_values[fit_zoom_mask],
                axes_index=1,
            )

        self._draw_single_peak_fill(
            1,
            x_values[fit_zoom_mask],
            fitted_values[fit_zoom_mask],
        )

        self.axes[1].set_xlim(
            x_min,
            x_max,
        )

        self._style_axis(
            axes_index=1,
            title="Zoomed Spectrum",
            show_legend=True,
        )


    def _draw_residual_panel(
        self,
        x_values: np.ndarray,
        residual_values: np.ndarray | None,
        roi_mask: np.ndarray,
    ):
        """Draw selected-peak residual only across the Window 1 ROI."""
        if residual_values is None:
            self._show_residual_unavailable()
            self._style_axis(
                axes_index=2,
                title="Residual Spectrum",
                show_legend=False,
            )
            return

        residual_mask = (
            roi_mask
            & np.isfinite(residual_values)
        )

        if np.count_nonzero(
            residual_mask
        ) < 2:
            self._show_residual_unavailable()
            self._style_axis(
                axes_index=2,
                title="Residual Spectrum",
                show_legend=False,
            )
            return

        self.residual_artist = self.plot_residual(
            x_values[residual_mask],
            residual_values[residual_mask],
            axes_index=2,
        )

        residual_x = x_values[
            residual_mask
        ]

        self.axes[2].set_xlim(
            float(np.min(residual_x)),
            float(np.max(residual_x)),
        )

        self._style_axis(
            axes_index=2,
            title="Residual Spectrum",
            show_legend=False,
        )


    def _show_zoomed_spectrum_message(self):
        """Show a message when no usable selected-peak fit is available."""
        self.axes[1].text(
            0.5,
            0.5,
            "No valid fitted peak available",
            ha="center",
            va="center",
            transform=self.axes[1].transAxes,
            fontweight="bold",
        )

        self._style_axis(
            axes_index=1,
            title="Zoomed Spectrum",
            show_legend=False,
        )


    def _show_residual_unavailable(self):
        """Show a message when selected-peak residual is unavailable."""
        self.axes[2].text(
            0.5,
            0.5,
            "Residual unavailable",
            ha="center",
            va="center",
            transform=self.axes[2].transAxes,
            fontweight="bold",
        )

    @staticmethod
    def _finite_or_zero(value) -> float:
        number = 0.0 if value is None else float(value)
        return number if np.isfinite(number) else 0.0

    def _fit_visible(self) -> bool:
        """Return whether the chosen view shows the fitted curve."""
        provider = getattr(self, "fill_provider", None)

        if provider is None:
            return True

        settings, _ = provider()

        return shows_fit(settings.view)

    def _draw_single_peak_fill(
        self,
        axes_index: int,
        x_values: np.ndarray,
        fitted_values: np.ndarray,
    ):
        """Fill under the fitted peak, down to the fitted baseline."""
        provider = getattr(self, "fill_provider", None)

        if provider is None or self.pixel_selection is None:
            return

        settings, baseline_type = provider()

        if settings.mode == "Off":
            return

        fit_result = self.pixel_selection.fit_result
        peak = fit_result.peak_position

        if peak is None or not np.isfinite(peak):
            return

        try:
            baseline = evaluate_baseline(
                x_values,
                float(peak),
                baseline_type,
                self._finite_or_zero(fit_result.baseline),
                self._finite_or_zero(fit_result.baseline_slope),
                self._finite_or_zero(fit_result.baseline_curvature),
            )
        except ValueError:
            return

        fitted = np.asarray(fitted_values, dtype=float)

        draw_peak_fill(
            self.axes[axes_index],
            x_values,
            baseline,
            [fitted - baseline],
            ["#1F77B4"],
            total_curve=fitted,
            total_color="red",
            settings=settings,
        )

    def plot_raw_spectrum(
        self,
        x_values,
        raw_values,
        axes_index: int,
    ):
        """Draw raw data as black dots with a dotted connecting line."""
        return self.axes[
            axes_index
        ].plot(
            x_values,
            raw_values,
            color="black",
            linestyle=":",
            linewidth=0.9,
            marker="o",
            markersize=2.5,
            markerfacecolor="black",
            markeredgecolor="black",
            label="Raw",
        )[0]


    def plot_fitted_curve(
        self,
        x_values,
        fitted_values,
        axes_index: int,
    ):
        """Draw selected peak's fitted model as a red line."""
        return self.axes[
            axes_index
        ].plot(
            x_values,
            fitted_values,
            color="red",
            linewidth=1.6,
            label="Fit",
        )[0]


    def plot_residual(
        self,
        x_values,
        residual_values,
        axes_index: int,
    ):
        """Draw selected-peak residual values and a zero reference."""
        artist = self.axes[
            axes_index
        ].plot(
            x_values,
            residual_values,
            linestyle="None",
            marker="o",
            markersize=2.5,
            markerfacecolor="black",
            markeredgecolor="black",
            label="Residual",
        )[0]

        self.axes[
            axes_index
        ].axhline(
            0.0,
            color="red",
            linewidth=1.0,
            linestyle="--",
        )

        return artist


    def _style_axis(
        self,
        axes_index: int,
        title: str,
        show_legend: bool,
    ):
        """Apply the existing Window 3 plot appearance."""
        axes = self.axes[
            axes_index
        ]

        axes.set_title(
            title,
            fontsize=11,
            fontweight="bold",
        )

        # Keep the pre-existing request for no axis-label text.
        axes.set_xlabel("")
        axes.set_ylabel("")

        axes.tick_params(
            labelsize=9,
        )

        for tick_label in (
            axes.get_xticklabels()
            + axes.get_yticklabels()
        ):
            tick_label.set_fontweight(
                "bold"
            )

        if show_legend:
            axes.legend(
                loc="best",
                frameon=False,
            )


    def clear_plot(self):
        """Clear all three axes and stored artist references."""
        for axes in self.axes:
            axes.clear()

        self.raw_artist = None
        self.fit_artist = None
        self.residual_artist = None