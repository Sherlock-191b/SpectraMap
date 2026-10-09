from __future__ import annotations


import numpy as np


from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
)
from matplotlib.figure import Figure



class PixelPlotCanvas(FigureCanvasQTAgg):
    """Display the selected peak's local fit, zoomed fit, and residual."""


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
        """Draw the local fitted spectrum, zoomed spectrum, and residual."""
        self.clear_plot()


        self.pixel_selection = (
            pixel_selection
        )


        x_values = (
            self.spectral_axis
        )


        raw_values = np.asarray(
            pixel_selection.raw_spectrum,
            dtype=float,
        ).reshape(-1)


        fitted_values = (
            pixel_selection.fitted_spectrum
        )


        residual_values = (
            pixel_selection.residual
        )


        fit_result = (
            pixel_selection.fit_result
        )


        if x_values.size != raw_values.size:
            raise ValueError(
                "The spectral axis and raw spectrum "
                "must have the same length."
            )


        if fitted_values is not None:
            fitted_values = np.asarray(
                fitted_values,
                dtype=float,
            ).reshape(-1)


        if residual_values is not None:
            residual_values = np.asarray(
                residual_values,
                dtype=float,
            ).reshape(-1)


        # ------------------------------------------------------
        # Local ROI / fitted-region spectrum
        # ------------------------------------------------------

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
            local_mask = (
                (x_values >= float(fit_minimum))
                & (x_values <= float(fit_maximum))
            )


        elif (
            fit_result.peak_position is not None
            and fit_result.fwhm is not None
        ):
            local_minimum = (
                float(fit_result.peak_position)
                - 3.0 * float(fit_result.fwhm)
            )

            local_maximum = (
                float(fit_result.peak_position)
                + 3.0 * float(fit_result.fwhm)
            )


            local_mask = (
                (x_values >= local_minimum)
                & (x_values <= local_maximum)
            )


        else:
            local_mask = np.ones(
                x_values.shape,
                dtype=bool,
            )


        if np.count_nonzero(
            local_mask
        ) >= 2:
            self.raw_artist = (
                self.plot_raw_spectrum(
                    x_values[local_mask],
                    raw_values[local_mask],
                    axes_index=0,
                )
            )


            if (
                fitted_values is not None
                and fitted_values.size
                == x_values.size
            ):
                self.fit_artist = (
                    self.plot_fitted_curve(
                        x_values[local_mask],
                        fitted_values[local_mask],
                        axes_index=0,
                    )
                )


            self.axes[0].set_xlim(
                float(x_values[local_mask][0]),
                float(x_values[local_mask][-1]),
            )


            self._style_axis(
                axes_index=0,
                title="ROI Fitted Spectrum",
                show_legend=True,
            )


        else:
            self.plot_raw_spectrum(
                x_values,
                raw_values,
                axes_index=0,
            )


            if (
                fitted_values is not None
                and fitted_values.size
                == x_values.size
            ):
                self.plot_fitted_curve(
                    x_values,
                    fitted_values,
                    axes_index=0,
                )


            self._style_axis(
                axes_index=0,
                title="ROI Fitted Spectrum",
                show_legend=True,
            )


        # ------------------------------------------------------
        # Zoomed spectrum: fitted peak ± 3 FWHM
        # ------------------------------------------------------

        if (
            fit_result.peak_position is not None
            and fit_result.fwhm is not None
            and fitted_values is not None
            and fitted_values.size == x_values.size
        ):
            peak_position = float(
                fit_result.peak_position
            )


            fwhm = float(
                fit_result.fwhm
            )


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
            ) >= 2:
                self.plot_raw_spectrum(
                    x_values[zoom_mask],
                    raw_values[zoom_mask],
                    axes_index=1,
                )


                self.plot_fitted_curve(
                    x_values[zoom_mask],
                    fitted_values[zoom_mask],
                    axes_index=1,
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


            else:
                self._show_zoomed_spectrum_message()


        else:
            self._show_zoomed_spectrum_message()


        # ------------------------------------------------------
        # Residual spectrum
        # ------------------------------------------------------

        if (
            residual_values is not None
            and residual_values.size == x_values.size
        ):
            self.residual_artist = (
                self.plot_residual(
                    x_values,
                    residual_values,
                    axes_index=2,
                )
            )


        else:
            self._show_residual_unavailable()


        self._style_axis(
            axes_index=2,
            title="Residual Spectrum",
            show_legend=False,
        )


        self.figure.subplots_adjust(
            hspace=0.55
        )


        self.draw_idle()


    def _show_zoomed_spectrum_message(self):
        """Show a message when no valid fitted peak is available."""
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
        """Show a message when residual data is unavailable."""
        self.axes[2].text(
            0.5,
            0.5,
            "Residual unavailable",
            ha="center",
            va="center",
            transform=self.axes[2].transAxes,
            fontweight="bold",
        )


    def plot_raw_spectrum(
        self,
        x_values,
        raw_values,
        axes_index: int,
    ):
        """Draw raw data as black points."""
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
        """Draw fitted data as a red line."""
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
        """Draw residual values and a zero reference line."""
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
        """Apply the standard Window 3 plot appearance."""
        axes = self.axes[
            axes_index
        ]


        axes.set_title(
            title,
            fontsize=11,
            fontweight="bold",
        )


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
        """Clear all axes and reset artist references."""
        for axis in self.axes:
            axis.clear()


        self.raw_artist = None
        self.fit_artist = None
        self.residual_artist = None