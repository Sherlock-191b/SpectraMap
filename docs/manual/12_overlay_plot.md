# The overlay plot

The window **Overlay Plot** draws the spectra of several pixels of a map in one figure. When the map has stored fits, the fitted curves are drawn with them. It opens with **Overlay spectra...** in the [heat-map editor](09_heatmap_editor.md#the-heat-map-editor). It is meant for comparing pixels, for example the centre and the edge of a flake, or a line scan across a boundary.

## Choosing the pixels

The list of spectra is a table. Every row is one pixel.

| Column | Meaning |
|---|---|
| **Show** | A checkbox that shows or hides the spectrum. |
| **Color** | A small colour swatch. Click it to choose another colour. |
| **Name** | The name in the legend. The name can be edited. |
| **Row** | The row of the pixel. |
| **Column** | The column of the pixel. |

| Control | Effect |
|---|---|
| Selection mode | **Single pixels** lets you pick pixels one by one. **Line across map** takes every pixel along a line that you draw. |
| **Add Pixels from Map...** | Opens the picker, a small window with the map in which you click. |
| **Remove Selected** | Removes the selected rows. |
| **Clear All** | Empties the list. |

Changing the selection mode clears the list. The question "Changing the mode clears the current spectra list. Continue?" asks you to confirm.

You can also add a pixel from the heat-map editor: right-click the pixel and choose **Add to overlay plot**.

### The picker

The picker stays open while you work, so that you can add many pixels. Click **Done** to close it.

- **Single pixels:** click a cell of the map. The pixel is added to the list. The first 30 picks are marked on the map with their numbers.
- **Line across map:** click where the line starts, then where it ends. Every pixel along the line is added, and the previous list is replaced. Click again to draw a new line.

| Message | Meaning |
|---|---|
| Click inside the map. | The click was outside the map. |
| Added pixel (row 3, column 5). | The pixel is in the list. |
| Pixel (row 3, column 5) is already in the list. | A pixel is added only once. |
| Now click where the line ends. | The first point of the line is set. |
| The line does not cross the map. | No pixel lies on the line. |
| 12 pixels selected along the line. Click again to draw a new line. | The list holds the pixels of the line. |



## The plot

The plot has the same toolbar as the other plots, with **Zoom**, **Back**, **Fit** and **Inspect**; **Inspect** reads the first visible spectrum. Without spectra, the plot shows "No spectra to show".

When the map holds fitted curves, the view and fill controls appear at the bottom of the control column. They choose whether the figure shows the original data, the fit or the components, and whether the area under them is shaded. In the picture, **Show:** is set to Original data, so only the spectra are drawn; the other entries add the fits on top of them. Fit curves always stay inside the region (the ROI) that was used for the map.

![The Overlay Plot with three pixels](images/12_01_overlay_three_pixels.png)

*Figure 12.1. The Overlay Plot with three pixels. Show is set to Original data, so only the spectra are drawn. The spectra are shifted vertically, so the numbers on the Y axis are not intensities.*

The toolbar is described in [Plot toolbar](14_common_tools.md#plot-toolbar), and the view and fill controls in [View and fill](14_common_tools.md#view-and-fill).

## Style

The style controls are in groups that open and close: tick the group to expand it and untick it to collapse it. They change the figure only. The button **Reset Style** restores every control to its default.

### Lines

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Plot type** | How the spectra are drawn. | Line | Line, Scatter, Line + Scatter |
| **Line style** | The style of the line. | Solid | Solid, Dashed, Dotted, Dash-dot |
| **Line width** | The width of the line. | 1.2 | 0.2 to 6 |
| **Marker** | The marker shape. | Circle | Circle, Square, Triangle, Diamond, Cross, Plus, Dot |
| **Marker size** | The marker size. | 4.0 | 1 to 20 |
| **Opacity** | How opaque the curves are. | 100 % | 10 to 100 % |
| **Fill under spectra** | Shades each spectrum down to its own lowest point, in its own colour. | Off | On or off |
| **Fill opacity** | How opaque the shading is. | 25 % | 5 to 100 % |

### Title and labels

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Font** | The font of all texts. | Default | Default, and those of Arial, Calibri, Cambria, Helvetica, Times New Roman, Verdana, DejaVu Sans and DejaVu Serif that are installed |
| **Title** | The title. | No title | Any text |
| **Title size** | The font size of the title. The checkbox **Bold** next to it makes the title bold; it is on at first. | 14 | 6 to 40 |
| **Title color** | The colour of the title. The button **Choose Color** opens a colour dialog. | Black | Any colour |
| **X label** | The label of the X axis. | From the map | Any text, or a preset |
| **Y label** | The label of the Y axis. | From the map | Any text, or a preset |
| **Label size** | The font size of the labels. The checkbox **Bold** next to it makes them bold; it is off at first. | 12 | 6 to 30 |
| **Number size** | The font size of the tick numbers. The checkbox **Bold** next to it makes them bold; it is off at first. | 10 | 6 to 30 |

### Axes and grid

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show grid** | Draws a grid. | Off | On or off |
| **Invert X axis** | Reverses the X axis. | Off | On or off |
| **Show Y axis numbers** | Shows the numbers of the Y axis. | On | On or off |
| **Tick direction** | The direction of the ticks. | out | out, in |
| **X min / max** | Fixes the X range. Empty fields mean automatic. | auto | Any numbers |
| **Y min / max** | Fixes the Y range. Empty fields mean automatic. | auto | Any numbers |
| **Data shown** | Which part of each spectrum is drawn. | Entire data | ROI, Entire data |

The labels **X label** and **Y label** offer presets. The presets for X are Raman Shift (cm⁻¹), Wavenumber (cm⁻¹), Wavelength (nm), Energy (eV), Frequency (THz), 2θ (°) and X. The presets for Y are Intensity (a.u.), Normalized Intensity (a.u.), Intensity (counts), Counts, Absorbance, Transmittance (%), Reflectance (%) and Y.

**Data shown** set to **ROI** draws only the spectral window that was used to build the map. **Entire data** draws the whole spectrum, so that widening the axis limits shows the data outside the region. Normalization and offset follow the X limits.

### Legend

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show legend** | Shows the legend. | On | On or off |
| **Location** | Where the legend sits. | best | best, upper right, upper left, lower left, lower right, center right, center left, lower center, upper center, center |
| **Font size** | The font size of the legend. | 9 | 6 to 24 |
| **Legend frame** | Draws a frame around the legend. | On | On or off |

### Data

| Control | Effect | Default | Choices |
|---|---|---|---|
| **Normalize** | Scales each spectrum on its own: **Maximum = 1** makes its highest point 1; **Min-Max (0 to 1)** makes its lowest point 0 and its highest point 1, so that all peaks get the same height. | None | None, Maximum = 1, Min-Max (0 to 1) |
| **Offset (x height)** | The vertical shift between the spectra, as a multiple of the height of the tallest spectrum. 1.0 stacks them one height apart. | 0.0 | -100 to 100 |

When you choose a normalization, the default Y label changes to "Normalized Intensity (a.u.)", and back when you choose None.

### Appearance

| Control | Effect | Default |
|---|---|---|
| **Background** | The colour of the background. | White (#FFFFFF) |
| **Frame color** | The colour of the frame. | Black (#000000) |
| **Frame width** | The width of the frame. 0 hides the frame. | 1.0 |



## Export

| Control | Effect | Default |
|---|---|---|
| **Image DPI** | The resolution of the exported image. | 300 (range 72 to 1200) |
| **Size (inches)** | The size of the exported figure. At its lowest value a field reads "as shown", which keeps the size of the figure in the window. Both fields go up to 40. | as shown |
| **Export Image** | Saves the figure. The formats are PNG, PDF, SVG, TIFF and JPEG. The suggested name is `overlay.png`. | |
| **Export CSV** | Saves the visible spectra as a table. The suggested name is `overlay.csv`. | |

If no spectrum is visible, the message "Nothing to export" says "There are no visible spectra." If an export fails, a dialog "Export failed" gives the reason.

The CSV file begins with lines that give the application, the time of the export, the overlay mode, the number of spectra, the axis labels, the part of the data shown, the normalization, the offset and, for every spectrum, its label.

The line of each spectrum also gives its row, its column and its position.

The table has two columns for each spectrum, named like its legend entry followed by X and Y.

## Messages

| Message | Meaning |
|---|---|
| No spectra to show | The list is empty, or every spectrum is hidden. |
| Nothing to export | No spectrum is visible. |
| Export failed | The file could not be written. |