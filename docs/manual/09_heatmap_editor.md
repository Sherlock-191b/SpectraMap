# The heat-map editor

The window **Heat-map editor** shows one fitted quantity of a map as a coloured picture, one cell for each pixel. It opens when **Generate heat map** has finished in the 2D Map Plotter (see [8. Peak model, baseline and heat map](08_2d_map_plotter.md#8-peak-model-baseline-and-heat-map)). In it you choose what to draw, filter out weak pixels without refitting, review and refit pixels, style the figure and export the picture or the data.

The window is titled "Heat-map editor". From top to bottom, the control column holds the buttons **Review and refit flagged pixels...** and **Overlay spectra...**, then the groups Quality filters, Map property, Spatial presentation and Colors, followed by the groups of the later sections.

## The window

- **The map** fills the main area. Only pixels with a valid fit are coloured; pixels without a peak have the no-peak colour.
- **The control column** holds the groups **Map property**, **Spatial presentation**, **Colors**, **No-peak data**, **Color bar**, **Value annotations**, **Text and labels**, **Outer frame**, **Scale bar** and **Export**, the quality filters, the buttons **Review and refit flagged pixels...** and **Overlay spectra...**, and, for deconvolution maps, the group **Component labeling**.
- **The status bar** shows the selected pixel: its coordinates, the fit status and the source of the fit, whether automatic or manual.

![The heat-map editor](images/09_01_heatmap_editor.png)

*Figure 9.1. The heat-map editor. Red: the control column. Green: the map with its color bar.*

Changes of style, filters and orientation are drawn at once. None of them refits a pixel.

## Working with the map

| Action | Effect |
|---|---|
| Double-click a pixel | Opens the window [Selected pixel spectrum](10_pixel_window.md#the-selected-pixel-spectrum-window) for that pixel. A single click does not open it. Only one such window is open at a time: a new double-click closes the old one. |
| Mouse wheel | Zooms around the mouse pointer. No key is needed. |
| Drag with the left button | Moves the map. |
| **Reset map view** | Shows the whole map again. |
| Right-click a pixel | Opens a menu for that pixel. |

The right-click menu has these entries.

| Entry | Effect |
|---|---|
| **Show pixel spectrum…** | Opens the pixel window. |
| **Add to overlay plot** / **Remove from overlay plot** | Adds the pixel to the list of the Overlay Plot, or removes it. |
| **Refit this pixel…** | Fits the pixel again. |
| **Mask pixel** / **Unmask pixel** | Excludes the pixel from the map, or includes it again. |
| **Restore automatic fit** | Returns to the original automatic result of the pixel. |
| **Show fit/review details…** | Shows the automatic fit and the mask state of the pixel. |



## Map property

| Control | Effect | Default | Choices |
|---|---|---|---|
| **Quantity:** | The fitted quantity that is drawn. | Peak position | Peak position, FWHM, Peak amplitude, Peak intensity, Peak area, Fit residual, R² |
| **Selected peak:** | The fitted peak that is drawn, for maps with several peaks. | Peak 1 | Peak 1, Peak 2, ... |

The title of the map follows the quantity until you type your own.

| Quantity | Meaning |
|---|---|
| Peak position | The X position of the peak, in the unit of the spectral axis. |
| FWHM | The full width at half maximum. |
| Peak amplitude | The height of the peak above the fitted baseline. |
| Peak intensity | The height of the fitted curve at the peak: the amplitude plus the baseline. |
| Peak area | The area under the peak, without the baseline. |
| Fit residual | The root mean square error of the fit of the pixel, in the units of the intensity. |
| R² | R squared of the fit. |

For Pseudo-Voigt maps, the mixing and its uncertainty can be drawn as well.



## Quality filters

The quality filters hide pixels from the picture. They work on the fit that exists and never refit.

| Control | Effect | Default | Range |
|---|---|---|---|
| Detection confidence slider | Keeps only pixels with stronger statistical evidence of a real peak. | 99 % | 90 %, 95 %, 98 %, 99 %, 99.5 %, 99.9 %, 99.99 % |
| Minimum R² slider | Hides fitted pixels whose R² is below this value. | 0.90 | 0 to 1 in steps of 0.01 |
| **Show only valid pixels** | Hides skipped, failed, unprocessed and low-R² pixels. | Off | On or off |
| **Reset filters to defaults** | Restores the detection confidence and the minimum R². | | |

The label of the first slider reads, for example, "Detection confidence: 99% (false-discovery rate ≤ 1%)". The levels correspond to the limit q of the peak test, from 0.1 for 90 % to 0.0001 for 99.99 %. For maps that have no detection data, the slider is switched off and the label reads "Detection confidence: not available for this map".

A summary line gives the effect, for example "Shown 124 of 192 pixels. No peak: 66. Failed: 2. Hidden by R²: 0. Hidden by confidence: 0. Masked: 0." For the map of the tutorial, the numbers are those of this example. They depend on your map and on the settings.

The minimum R² slider starts at 0.90, and **Reset filters to defaults** sets it to 0.90 again. The limit that the fit itself applies is 0.85, so a pixel with an R² between 0.85 and 0.90 is a valid fit that the picture hides at first. Move the slider down to show it.


## Spatial presentation

| Control | Effect | Default | Choices |
|---|---|---|---|
| **Mode:** | How the spatial axes are shown. | Micron-axis heatmap | Micron-axis heatmap, Scale-bar heatmap |
| **Reset map view** | Shows the whole map again. | | |

Four buttons change the orientation of the picture. They change the display only, not the data or the pixel coordinates.

| Control | Effect |
|---|---|
| **Rotate 90° ↻** | Turns the whole map by 90° clockwise. Click again to keep turning. |
| **Flip ↔** | Mirrors the map left to right. |
| **Flip ↕** | Mirrors the map top to bottom. |
| **Reset orientation** | Returns the map to its original orientation. |

In the mode **Micron-axis heatmap**, the axes carry the position along X and Y in the scan unit. The mode **Scale-bar heatmap** removes the axis labels and the ticks.

## Colors

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Palette source** | Where the colours come from. | Built-in Matplotlib palette | Built-in Matplotlib palette, Custom palette |
| **Palette** | The built-in colour map. Each entry shows a preview strip. | viridis | The Matplotlib palettes |
| **Number of colors** | The number of colours of a custom palette. | 3 colors | 2 colors, 3 colors |
| **Color 1**, **Color 2**, **Color 3** | The colours of a custom palette. Each is a button that opens a colour dialog. | #0103A9, #FFFF00, #261005 | Any colour |
| **Middle color position** | Where the middle colour sits between the ends. | 0.50 | 0.01 to 0.99 |
| **Reverse color mapping** | Swaps the two ends of the colour map. | Off | On or off |

The colour range is automatic by default.

## No-peak data

| Control | Effect | Default |
|---|---|---|
| **No-peak color:** | The colour of pixels without a displayable peak. A button opens a colour dialog. | Light grey (#D3D3D3) |

## Color bar

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show color bar** | Draws the colour bar. | On | On or off |
| **Position** | The side of the map. | right | left, right, top, bottom |
| **Heading** | The text next to the bar. | Empty | Any text |
| **Heading size** | The font size of the heading. | 11 | 6 to 48 |
| **Heading weight** | The weight of the heading. | normal | normal, bold |
| **Number of ticks** | The number of major ticks. | 5 | 2 to 20 |
| **Tick-label size** | The font size of the tick labels. | 9 | 6 to 32 |
| **Tick-number weight** | The weight of the tick labels. | normal | normal, bold |
| **Tick-label side** | The side on which the numbers are written. | same | same, opposite, both, hidden |
| **Distance from map** | The gap between map and bar. | 10.0 | 0 to 100 |

## Value annotations

| Control | Effect | Default | Range |
|---|---|---|---|
| **Show values in map cells** | Writes the value of the pixel into its cell. | Off | On or off |
| **Decimal places** | The number of decimals. | 2 | 0 to 8 |

When you switch on **Show values in map cells**, a dialog "Show values in map cells?" warns that a value will be placed in every valid cell and that labels may overlap on a dense grid. You can zoom in and switch the option off at any time.

## Text and labels

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show title** | Draws the title. | On | On or off |
| **Title** | The title text. | The name of the quantity | Any text |
| **Title size** | The font size. | 16 | 6 to 72 |
| **Title color** | The colour of the title. | Black | Any colour |
| **Title weight** | The weight of the title. | normal | normal, bold |
| **Title alignment** | Where the title sits. | center | left, center, right |

## Outer frame

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show outer frame** | Draws a frame around the whole map. | On | On or off |
| **Frame color** | The colour of the frame. | Black | Any colour |
| **Frame width** | The width of the line. | 1.5 | 0.1 to 20 |
| **Frame style** | The style of the line. | solid | solid, dashed, dotted, dashdot |
| **Frame opacity** | How opaque the frame is. | 1.00 | 0 to 1 in steps of 0.05 |

## Scale bar

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show scale bar** | Draws a scale bar. | Off | On or off |
| **Position** | Where the bar sits. | inside bottom-right | inside bottom-left, inside bottom-center, inside bottom-right, inside top-left, inside top-center, inside top-right, inside center-left, inside center, inside center-right, outside top, outside bottom, outside left, outside right |
| **Length** | The length of the bar, in the scan unit of the map. | 5.0 | 0.001 up to the size of the map |
| **Bar width** | The thickness of the bar. | 3.0 | 0.1 to 20 |
| **Bar color** | The colour of the bar. | Black | Any colour |
| **Show length label** | Writes a label next to the bar. | On | On or off |
| **Automatic label from length** | Builds the label from the length and the unit, for example "5 µm". | On | On or off |
| **Label** | The label text. Available when the automatic label is off. | 5 µm | Any text |
| **Label size** | The font size of the label. | 10 | 6 to 48 |
| **Label weight** | The weight of the label. | normal | normal, bold |
| **Label color** | The colour of the label. | Black | Any colour |
| **Label position** | Where the label sits relative to the bar. | below | above, below, left, right |

## Component labeling

This group appears only for maps from the deconvolution workflow. In such a map, components of the same model with nothing fixed are interchangeable, so SpectraMap needs a rule to decide which one is called Peak 1, Peak 2 and so on in every pixel.

| Control | Effect | Default | Choices |
|---|---|---|---|
| Rule | How the components are labelled. | Closest to representative fit | Closest to representative fit, Left to right |
| **Apply to current map** | Relabels the pixels that are already fitted, without refitting. | | |

The rule is remembered for new fits, for the pixel window and for batch refits.

## Review and overlay

| Control | Effect |
|---|---|
| **Review and refit flagged pixels...** | Opens the dialog for reviewing and refitting flagged pixels. See [Reviewing and refitting flagged pixels](11_review_and_refit.md#reviewing-and-refitting-flagged-pixels). |
| **Overlay spectra...** | Opens a window that plots several pixel spectra together. See [The overlay plot](12_overlay_plot.md#the-overlay-plot). |

<!-- the overlay plot is linked in the table -->

## Export

| Control | Effect | Default | Choices |
|---|---|---|---|
| DPI | The resolution of the saved image. | 300 | 72, 96, 150, 200, 300, 400, 600, 1200 |
| **Save image...** | Saves the map as you see it. The dialog "Save heat map image" offers PNG, TIFF, PDF, SVG and EPS. | | |
| **Export complete data CSV...** | Saves the fitted values of every pixel as a table. | | |

The CSV file has one row for each pixel, with the position, the fitted values and their uncertainties, the fit status and the review message. Its columns are listed in [Files that map2d writes](15_command_line.md#files-that-map2d-writes).



## Messages

| Message | Meaning |
|---|---|
| Shown 124 of 192 pixels. No peak: 66. Failed: 2. Hidden by R²: 0. Hidden by confidence: 0. Masked: 0. | The summary of the quality filters. |
| Detection confidence: not available for this map | The map has no peak-test data. |
| Show values in map cells? | A warning before values are written into the cells. |
| Ready | The status bar when no pixel is selected. |