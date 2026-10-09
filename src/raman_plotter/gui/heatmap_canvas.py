"""Interactive Matplotlib canvas for Window 2."""


import numpy as np


from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
)
from matplotlib.figure import Figure


from PySide6.QtCore import Signal


from ..core.data_models import (
    ApplicationDataset,
    FitResultMap,
    PixelSelection,
    SingleFitResult,
)
from ..visualization.colorbar_manager import (
    create_colorbar,
    remove_colorbar,
)
from ..visualization.heatmap_renderer import (
    render_heatmap,
)
from ..visualization.scalebar_manager import (
    draw_scalebar,
    remove_scalebar,
)



class HeatmapCanvas(FigureCanvasQTAgg):
    """Render and interact with the fitted heat map."""


    pixel_selected = Signal(object)
    pixel_hovered = Signal(object)


    def __init__(
        self,
        application_dataset: ApplicationDataset,
        plot_settings,
        parent=None,
    ):
        self.figure = Figure(
            figsize=(7, 6),
            layout=None,
        )


        self.axes = self.figure.add_axes(
            [
                0.12,
                0.12,
                0.70,
                0.76,
            ]
        )


        super().__init__(
            self.figure
        )


        self.setParent(
            parent
        )


        self.application_dataset = (
            application_dataset
        )

        self.plot_settings = plot_settings


        self.image_artist = None

        self.colorbar = None


        self._press_event = None

        self._drag_started = False

        self._drag_threshold_pixels = 5

        self._initial_limits = None


        self._connect_events()

        self.render()


    def _connect_events(self):
        """Connect Matplotlib mouse events."""
        self.mpl_connect(
            "scroll_event",
            self.zoom_at_cursor,
        )


        self.mpl_connect(
            "button_press_event",
            self._on_press,
        )


        self.mpl_connect(
            "button_release_event",
            self._on_release,
        )


        self.mpl_connect(
            "motion_notify_event",
            self.pan_map,
        )


    def render(self):
        """Redraw the map and optional decorations."""
        self._remove_colorbar()

        remove_scalebar(
            self.axes
        )


        self.image_artist = render_heatmap(
            self.axes,
            self.application_dataset,
            self.plot_settings,
        )


        if self.plot_settings.colorbar.visible:
            unit = self._quantity_unit(
                self.plot_settings.quantity
            )


            self.colorbar = create_colorbar(
                figure=self.figure,
                axes=self.axes,
                image_artist=self.image_artist,
                colorbar_settings=self.plot_settings.colorbar,
                quantity_name=self.plot_settings.quantity,
                quantity_unit=unit,
            )


        if self.plot_settings.scalebar.visible:
            draw_scalebar(
                self.axes,
                self.application_dataset
                .spectral_dataset
                .metadata,
                self.plot_settings.scalebar,
            )


        self._initial_limits = (
            self.axes.axis()
        )


        self.draw_idle()


    def _remove_colorbar(self):
        """Remove the current color bar safely."""
        if self.colorbar is None:
            return


        remove_colorbar(
            self.colorbar
        )

        self.colorbar = None


    @staticmethod
    def _quantity_unit(
        quantity: str,
    ) -> str:
        """Return the display unit for a mapped property."""
        if quantity in {
            "peak_position",
            "fwhm",
        }:
            return "cm⁻¹"


        if quantity in {
            "peak_amplitude",
            "peak_intensity",
        }:
            return "CCD cts"


        if quantity == "peak_area":
            return "CCD cts × cm⁻¹"


        return "arb. units"


    def get_selected_fit_result_map(
        self,
    ) -> FitResultMap:
        """Return the result map for the currently selected peak."""
        peak_result_maps = (
            self.application_dataset.peak_result_maps
        )


        if not peak_result_maps:
            return (
                self.application_dataset.fit_result_map
            )


        selected_peak_index = (
            self.plot_settings.selected_peak_index
        )


        if selected_peak_index < 0:
            selected_peak_index = 0


        if selected_peak_index >= len(
            peak_result_maps
        ):
            selected_peak_index = (
                len(peak_result_maps) - 1
            )


        return peak_result_maps[
            selected_peak_index
        ]


    def zoom_at_cursor(
        self,
        event,
    ):
        """Zoom around the mouse cursor."""
        if event.inaxes != self.axes:
            return


        if (
            event.xdata is None
            or event.ydata is None
        ):
            return


        scale = (
            1 / 1.2
            if event.button == "up"
            else 1.2
        )


        x_limits = self.axes.get_xlim()

        y_limits = self.axes.get_ylim()


        x_left = (
            event.xdata
            - (
                event.xdata
                - x_limits[0]
            )
            * scale
        )


        x_right = (
            event.xdata
            + (
                x_limits[1]
                - event.xdata
            )
            * scale
        )


        y_bottom = (
            event.ydata
            - (
                event.ydata
                - y_limits[0]
            )
            * scale
        )


        y_top = (
            event.ydata
            + (
                y_limits[1]
                - event.ydata
            )
            * scale
        )


        self.axes.set_xlim(
            x_left,
            x_right,
        )

        self.axes.set_ylim(
            y_bottom,
            y_top,
        )

        self.draw_idle()


    def _on_press(
        self,
        event,
    ):
        """Start a drag or immediately handle a double-click."""
        if event.inaxes != self.axes:
            return


        if event.button != 1:
            return


        if getattr(
            event,
            "dblclick",
            False,
        ):
            pixel = (
                self.get_pixel_from_event(
                    event
                )
            )


            if pixel is None:
                return


            row, column = pixel


            print(
                "PIXEL SELECTED:",
                row,
                column,
            )


            self.pixel_selected.emit(
                self.get_pixel_selection(
                    row,
                    column,
                )
            )


            return


        self._press_event = event

        self._drag_started = False


    def pan_map(
        self,
        event,
    ):
        """Pan while the left mouse button is dragged."""
        if self._press_event is None:
            return


        if event.inaxes != self.axes:
            return


        if (
            event.xdata is None
            or event.ydata is None
        ):
            return


        press = self._press_event


        if (
            press.x is None
            or press.y is None
        ):
            return


        distance = np.hypot(
            event.x - press.x,
            event.y - press.y,
        )


        if distance < self._drag_threshold_pixels:
            return


        self._drag_started = True


        dx = (
            press.xdata
            - event.xdata
        )

        dy = (
            press.ydata
            - event.ydata
        )


        x_limits = self.axes.get_xlim()

        y_limits = self.axes.get_ylim()


        self.axes.set_xlim(
            x_limits[0] + dx,
            x_limits[1] + dx,
        )


        self.axes.set_ylim(
            y_limits[0] + dy,
            y_limits[1] + dy,
        )


        self.draw_idle()


    def _on_release(
        self,
        event,
    ):
        """End a left-button drag."""
        if event.button != 1:
            return


        self._press_event = None

        self._drag_started = False


    def fit_to_window(self):
        """Restore the complete map view."""
        if self._initial_limits is None:
            return


        self.axes.axis(
            self._initial_limits
        )

        self.draw_idle()


    def reset_view(self):
        """Restore the initial rendered view."""
        self.fit_to_window()


    def get_pixel_from_event(
        self,
        event,
    ):
        """Convert a plot event into row and column indices."""
        if event.inaxes != self.axes:
            return None


        if (
            event.xdata is None
            or event.ydata is None
        ):
            return None


        metadata = (
            self.application_dataset
            .spectral_dataset
            .metadata
        )


        if metadata.scan_width <= 0:
            return None


        if metadata.scan_height <= 0:
            return None


        if not (
            0.0
            <= event.xdata
            <= metadata.scan_width
        ):
            return None


        if not (
            0.0
            <= event.ydata
            <= metadata.scan_height
        ):
            return None


        pixel_width = (
            float(
                metadata.scan_width
            )
            / metadata.size_x
        )


        pixel_height = (
            float(
                metadata.scan_height
            )
            / metadata.size_y
        )


        column = min(
            int(
                np.floor(
                    event.xdata
                    / pixel_width
                )
            ),
            metadata.size_x - 1,
        )


        row = min(
            int(
                np.floor(
                    event.ydata
                    / pixel_height
                )
            ),
            metadata.size_y - 1,
        )


        if not (
            0
            <= row
            < metadata.size_y
            and 0
            <= column
            < metadata.size_x
        ):
            return None


        return row, column


    def get_pixel_selection(
        self,
        row: int,
        column: int,
    ) -> PixelSelection:
        """Create a Window 3 selection object for the selected peak."""
        dataset = (
            self.application_dataset
            .spectral_dataset
        )


        fit_map = (
            self.get_selected_fit_result_map()
        )


        status = str(
            fit_map.fit_status[
                row,
                column,
            ]
        )


        fitted = None


        if fit_map.fitted_curves is not None:
            fitted = fit_map.fitted_curves[
                row,
                column,
                :,
            ].copy()


        raw = dataset.spectra[
            row,
            column,
            :,
        ].copy()


        residual = None


        if fitted is not None:
            residual = raw - fitted


        def finite_or_none(
            value,
        ):
            if value is None:
                return None


            if not np.isfinite(
                value
            ):
                return None


            return float(value)


        fit_result = SingleFitResult(
            peak_position=finite_or_none(
                fit_map.peak_position[
                    row,
                    column,
                ]
            ),
            peak_amplitude=finite_or_none(
                fit_map.peak_amplitude[
                    row,
                    column,
                ]
            ),
            peak_intensity=finite_or_none(
                fit_map.peak_intensity[
                    row,
                    column,
                ]
            ),
            fwhm=finite_or_none(
                fit_map.fwhm[
                    row,
                    column,
                ]
            ),
            peak_area=finite_or_none(
                fit_map.peak_area[
                    row,
                    column,
                ]
            ),
            fit_residual=finite_or_none(
                fit_map.fit_residual[
                    row,
                    column,
                ]
            ),


            r_squared=finite_or_none(
                fit_map.r_squared[
                    row,
                    column,
                ]
            ),


            baseline=finite_or_none(
                fit_map.baseline[
                    row,
                    column,
                ]
            ),


            baseline_slope=finite_or_none(
                fit_map.baseline_slope[
                    row,
                    column,
                ]
            ),


            baseline_curvature=finite_or_none(
                fit_map.baseline_curvature[
                    row,
                    column,
                ]
            ),


            detected_peak_position=finite_or_none(
                fit_map.detected_peak_position[
                    row,
                    column,
                ]
            ),


            initial_fwhm=finite_or_none(
                fit_map.initial_fwhm[
                    row,
                    column,
                ]
            ),


            fit_minimum=finite_or_none(
                fit_map.fit_minimum[
                    row,
                    column,
                ]
            ),


            fit_maximum=finite_or_none(
                fit_map.fit_maximum[
                    row,
                    column,
                ]
            ),


            fitted_curve=fitted,
            fit_status=status,
        )


        return PixelSelection(
            row_index=row,
            column_index=column,
            x_position=float(
                dataset.x_coordinates[
                    row,
                    column,
                ]
            ),
            y_position=float(
                dataset.y_coordinates[
                    row,
                    column,
                ]
            ),
            raw_spectrum=raw,
            fitted_spectrum=fitted,
            residual=residual,
            fit_result=fit_result,
        )