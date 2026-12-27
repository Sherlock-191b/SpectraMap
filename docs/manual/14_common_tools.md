# Tools shared by several windows

Some tools look and work the same in many windows. They are described once here, and the chapters on the windows link to this chapter.

## Plot toolbar

Most plots have a vertical toolbar with the buttons **Zoom**, **Back**, **Fit** and **Inspect**. A fifth button, **Pick**, appears only when you can set peak centres on the plot. The toolbar is in the 1D Plotter, in the two deconvolution windows, in the Overlay Plot, in the ROI Peak Fit Results window and, with a small symbol in front of each name, in the preview of the 2D Map Plotter.

| Button | What it does |
|---|---|
| **Zoom** | Switches rectangle zoom on. Drag a rectangle on the plot to zoom into it. |
| **Back** | Restores the previous view, one step for each click. |
| **Fit** | Resets the plot to the full data range. |
| **Inspect** | Switches inspection on. Click the plot to read the clicked position and the nearest measured sample. |
| **Pick** | Click the plot to set the centre of a peak. The button is visible only while starting values for the peaks can be set, for example with the seeding set to Manual. |

**Zoom**, **Inspect** and **Pick** are modes, and only one of them is active at a time. Switching one on switches the others off. Click an active button again to leave the mode.

### Inspect

With **Inspect** on, the group **Coordinate inspection** appears next to the plot. It has two lines of read-only fields that you can select and copy.

| Field | Shows |
|---|---|
| **Clicked** (X and Y) | The position of your click. |
| **Nearest sample** (X and Y) | The closest measured point. In the 2D Map Plotter the second field is the nearest intensity. |

The button **Copy nearest sample** puts the nearest sample on the clipboard as text. In the 2D Map Plotter, you can paste it into an ROI or a reference field. A marker shows the nearest sample on the plot. The marker is not part of an exported figure.



## View and fill

Plot windows that show a fit have the same three controls. In the 1D Plotter they form the group **Plot view and fill**.

| Control | Effect | Default | Choices |
|---|---|---|---|
| **Show:** | Which layers the plot shows. | Original data + fit | Original data, Original data + fit, Original data + fit + components |
| **Fill:** | Which curves are shaded down to the baseline. Available when a fit is shown. | Off | Off, Components, Total fit, Both |
| **Opacity:** | How opaque the shading is. Available when a fill is chosen. | 0.25 | 0.05 to 1.00 in steps of 0.05 |

**Original data** shows the measured spectrum only. **Original data + fit** adds the total fit, and **Original data + fit + components** adds each peak. **Components** shades each peak down to the baseline. **Total fit** shades the whole fitted curve down to the baseline. **Both** shades the total fit lightly with the components on top. In a view without components, any fill shades the total fit.

The controls are in the 1D Plotter ([Plot view and fill](05_1d_plotter.md#plot-view-and-fill)), the ROI Peak Fit Results window, the ROI Deconvolution Workbench, the Selected pixel spectrum window and the Overlay Plot.

In the 1D Plotter and in the window ROI Peak Fit Results, **Show** starts at Original data + fit. In the workbench it starts at Original data + fit + components. In the pixel window it starts at Original data + fit for a single-peak map and at Original data + fit + components for a deconvolution map. In the Overlay Plot it starts at Original data, and the controls appear only when the map holds fitted curves.

## Figure appearance

Each window that draws a figure lets you change how it looks. The controls differ from window to window.

| Window | Where | What you can set |
|---|---|---|
| 1D Plotter | Group **Plot Settings** | Plot type, title, X and Y labels, line colour and width, marker colour and size, grid and legend. See [Plot Settings](05_1d_plotter.md#plot-settings). |
| ROI Peak Fit Results | Groups **Text and Axes**, **Legend**, **Original Data**, **Total Fit**, **Individual Peaks**, **Baseline and Residual** | Titles, labels, font sizes, bold and italic text, frame, grid, legend, and the colour, line type and thickness of every curve. See [The ROI Peak Fit Results window](06_fit_results_window.md#the-roi-peak-fit-results-window). |
| ROI Deconvolution Workbench | Group **Plot Appearance & Export** | Title, legend, axis labels and numbers, frame thickness and every curve. See [The ROI Deconvolution Workbench](07_deconvolution_workbench.md#the-roi-deconvolution-workbench). |
| Heat-map editor | Groups **Colors**, **Color bar**, **Text and labels**, **Outer frame**, **Scale bar** and others | The colour map, the colour bar, the title, the frame, the scale bar and the values in the cells. See [The heat-map editor](09_heatmap_editor.md#the-heat-map-editor). |
| Overlay Plot | The style groups | Lines, text and axes, legend, normalization, background and frame. See [The overlay plot](12_overlay_plot.md#style). |

The changes are drawn at once and change the figure only, never the data or the fit.

### Labels and math text

The label fields of the plot windows take any text. Their lists offer common labels, such as "Raman shift (cm⁻¹)" or "Intensity (a.u.)". A preset changes the text only; it does not convert the plotted data or the units.

Labels may contain math text between dollar signs. For example, the text `Raman shift (cm$^{-1}$)` is drawn with a raised minus one, and `CO$_2$` with a lowered 2.

## Copying and exporting

### Image resolution and formats

Every window that exports an image has a resolution field. The default is 300 DPI everywhere.

| Window | Formats of the image | Resolution |
|---|---|---|
| Heat-map editor | PNG, TIFF, PDF, SVG, EPS | A list: 72, 96, 150, 200, 300, 400, 600, 1200 |
| ROI Peak Fit Results | PNG, TIFF, SVG, PDF | A number from 100 to 1200 |
| ROI Deconvolution Workbench | PNG, JPEG, TIFF, PDF, SVG | A number from 72 to 1200 |
| Overlay Plot | PNG, PDF, SVG, TIFF, JPEG | A number from 72 to 1200 |
| 1D Plotter | PNG, TIFF, PDF, SVG, EPS | Fixed at 300 |
| Selected pixel spectrum | PNG, TIFF, PDF, SVG, EPS | Fixed at 300 |

The save dialog of the 1D Plotter is titled "Save heat map image", like the one of the heat-map editor. The save dialog of the pixel window is titled "Save spectrum image".

Use PDF or SVG for figures that you want to edit or print at any size. Use PNG or TIFF for a fixed size.

### Copying values

| Where | How |
|---|---|
| ROI Peak Fit Results | **Copy Results to Clipboard** copies the whole report as plain text. The button then reads "Copied". |
| ROI Deconvolution Workbench | Select cells of the model comparison and press Ctrl+C to copy them as tab-separated text. |
| Selected pixel spectrum | Select rows of the parameter table and press Ctrl+C to copy them as tab-separated text. |
| Plots with **Inspect** | **Copy nearest sample** copies the nearest measured point. |