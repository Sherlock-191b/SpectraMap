# The ROI Peak Fit Results window

The window **ROI Peak Fit Results** shows one fit of the 1D Plotter: the data, the fitted curve, its peaks, the residual, and a written report. It also lets you restyle the figure and export it. It opens when you run a fit with **Run ROI Fit** in the 1D Plotter (see [ROI Peak Fitting](05_1d_plotter.md#roi-peak-fitting)).

Only one such window is open at a time: a new fit closes the old window and opens a new one.



## The window

- **The plot** shows the fit. It redraws at once whenever you change a setting.
- **The settings panel** is a scrolling column of groups: **Text and Axes**, **Legend**, **Original Data**, **Total Fit**, **Individual Peaks**, **Baseline and Residual** and **Export**, and the view and fill controls described below.
- **The report** is the text panel headed **Fit Results**.

The settings change only how the figure looks. They never change the fit.

![The window ROI Peak Fit Results](images/06_01_fit_results_full.png)

*Figure 6.1. The window ROI Peak Fit Results. Red: the plot with its toolbar. Yellow: the settings panel. Green: the Fit Results report.*

In the settings panel, the view and fill controls (**Show:**, **Fill:** and **Opacity:**) sit between the groups **Original Data** and **Total Fit**.

## Fit Results

The report is plain text that you can read in the window and copy.

| Control | Effect |
|---|---|
| **Copy Results to Clipboard** | Copies the whole report as plain text. The button caption changes to **Copied** to confirm. |

The report names the selected region, the number of data points, the baseline and the peak model. It gives the overall fit with R², RMSE, AIC and BIC, and then a block for each peak with its position, height, FWHM, area and equation, written with the units of the axes. The report does not show uncertainties; the command line writes them to its summary file. A label below the report lists the warnings, or reads "No warnings."

![The Fit Results report of the two-peak fit of the tutorial](images/06_02_fit_results_report.png)

*Figure 6.2. The Fit Results report of the two-peak fit of the tutorial.*

In the picture, the report begins with the heading FIT RESULTS, the selected region, the number of data points, the baseline and the peak model. Then follow the overall fit, with R², RMSE, AIC and BIC, and a block for each peak with its position, height, FWHM, area and equation.

If the fit has warnings, the report ends with a block headed Warnings, with one line for each warning.

### Warnings

A warning means that a result should not be trusted without a second look. These are the warnings of the review of a 1D fit.

| Warning | Meaning | What to do |
|---|---|---|
| The fit is classified as invalid. | The fit did not pass the validity checks of SpectraMap. | Change the region, the model or the number of peaks. |
| R squared 0.124 is below 0.85. | The fit explains too little of the data. The number is the R² of your fit. | Check the region and the number of peaks. A region without a peak gives a low R². |
| Peak 1: the FWHM uncertainty is 134% of the width. | The width is poorly determined: its uncertainty is more than 30 % of its value. | Use more points, a better region or fewer peaks. |
| Peak 1: the height is 3.0 times the noise level, below 5. | The peak is too weak for a reliable position and width. The noise level is estimated from the point-to-point scatter of the residual. | Treat the numbers of this peak with caution. |
| 1 component(s) lie too close to an ROI boundary. | A peak sits at the edge of the region, so its shape is cut off. | Widen the region. |

The limits are 0.85 for R², 30 % for the relative width uncertainty and 5 for the height-to-noise ratio. Two further messages can appear. The first says that a component is too broad relative to the selected region and may be absorbing baseline or broad-shape structure. The second says that the line shape may not match the data or a component may be missing, and suggests trying Pseudo-Voigt or looking at the residual plot.

## Text and Axes

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Title:** | The title above the figure. | Empty | Any text |
| **X label:** | The label of the X axis. | From the data | Any text, or a preset |
| **Y label:** | The label of the Y axis. | From the data | Any text, or a preset |
| **Title size:** | The font size of the title. | 16 | 6 to 48 |
| **Bold title** | Makes the title bold. | On | On or off |
| **Italic title** | Makes the title italic. | Off | On or off |
| **X label size:** | The font size of the X label. | 12 | 6 to 40 |
| **Y label size:** | The font size of the Y label. | 12 | 6 to 40 |
| **Bold X and Y labels** | Makes both labels bold. | | On or off |
| **Axis-number size:** | The font size of the tick numbers. | 10 | 6 to 32 |
| **Bold axis numbers** | Makes the tick numbers bold. | | On or off |
| **Frame color:** | The colour of the frame around the plot. | | Any colour |
| **Frame thickness:** | The width of the frame line. | 1.0 | 0.1 to 8 |
| **Show grid** | Draws a grid. | Off | On or off |

You can write mathematical text between dollar signs, for example `cm$^{-1}$`, `CO$_2$`, `$\lambda$ (nm)` or `$I_{max}$`. The label lists offer the same presets as in [Plot Settings](05_1d_plotter.md#plot-settings); a preset changes the text only.

Every colour field in this window is a text box with a small swatch next to it. Click the swatch to choose a colour in a dialog, or type a colour name or code in the box. An entry that is not a valid colour falls back to the default colour of that curve.

## Legend

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show legend** | Shows the legend. | On | On or off |
| **Position:** | Where the legend sits. | Best | Best, Upper Right, Upper Left, Lower Right, Lower Left, Center Right, Center Left, Upper Center, Lower Center |
| **Text size:** | The font size of the legend. | 9 | 6 to 30 |
| **Bold legend text** | Makes the legend text bold. | | On or off |

## Original Data

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show original data** | Shows the measured points. | On | On or off |
| **Marker:** | The marker shape. | | Circle, Square, Triangle Up, Triangle Down, Diamond, Plus, Cross, No Marker |
| **Marker size:** | The marker size. | 4 | 1 to 30 |
| **Data color:** | The colour of the data. | | Any colour |
| **Connect data points** | Draws a line through the points. | On | On or off |
| **Line type:** | The style of that line. | | Dotted, Dashed, Dash-dot, Solid, No Line |
| **Line thickness:** | The width of that line. | 1.2 | 0.1 to 10 |

## Total Fit

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show total fit** | Shows the sum of all peaks and the baseline. | On | On or off |
| **Fit color:** | The colour of the fitted curve. | | Any colour |
| **Line type:** | The style of the curve. | Solid | Solid, Dashed, Dash-dot, Dotted |
| **Line thickness:** | The width of the curve. | 2.2 | 0.1 to 12 |

## Individual Peaks

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show individual peaks** | Shows each fitted peak separately. | Off | On or off |
| **Color scheme:** | The colours of the peaks. | | Automatic Colors, Blue, Green, Purple, Orange, Gray, Black |
| **Line type:** | The style of the peak curves. | | Dashed, Solid, Dash-dot, Dotted |
| **Line thickness:** | The width of the peak curves. | 1.4 | 0.1 to 10 |

With **Automatic Colors**, each peak gets its own colour. Any other choice gives all peaks that one colour.

## Baseline and Residual

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show fit baseline** | Shows the local baseline that was fitted with the peaks. | On | On or off |
| **Baseline color:** | The colour of the baseline. | | Any colour |
| **Baseline line type:** | The style of the baseline. | | Dotted, Dashed, Solid, Dash-dot |
| **Baseline thickness:** | The width of the baseline. | 1.4 | 0.1 to 10 |
| **Show residual** | Shows the difference between data and fit. | Off | On or off |
| **Residual color:** | The colour of the residual. | | Any colour |
| **Residual line type:** | The style of the residual. | | Dotted, Dashed, Solid, Dash-dot |
| **Residual thickness:** | The width of the residual. | 1.2 | 0.1 to 10 |

> **Tip.** Switch on **Show residual** after every fit. A residual that is flat noise around zero means the model describes the data. A residual with a wave or a shoulder means it does not: try another line shape or another number of peaks.

## View and fill

The view and fill controls choose what the figure shows and whether the area under the peaks is shaded. They are the same in several windows.

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show:** | The layers of the figure. | | Original data; Original data + fit; Original data + fit + components |
| **Fill:** | Which curves are shaded down to the baseline. | Off | Off, Components, Total fit, Both |
| **Opacity:** | How opaque the shading is. | 0.25 | 0.05 to 1.0 |

With **Components**, each peak is shaded down to the baseline. With **Total fit**, the whole fitted curve is shaded. With **Both**, the total fit is shaded lightly and the components on top. In a view without components, any fill shades the total fit. **Fill:** and **Opacity:** are switched off in the view **Original data**, which has no fit, and **Opacity:** is available only when a fill is chosen.

The view and fill controls are described in [View and fill](14_common_tools.md#view-and-fill).

## Export

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Image DPI:** | The resolution of the exported image. | 300 | 100 to 1200 in steps of 50 |
| **Export Current Preview...** | Saves the figure as you see it. The formats are PNG, TIFF, SVG and PDF. | | |
| **Export Fit Data CSV...** | Saves the displayed curves as a CSV table. | | |

After a successful export, a message confirms the file ("Fit Figure Exported" or "Fit Data Exported") and gives its path. If something goes wrong, the message "Fit Figure Export Failed" or "Fit Data Export Failed" explains why.

The curves file has the columns X, Data, Total Fit, Fit Baseline, Residual and one column for each peak (Peak 1, Peak 2 and so on). The suggested name is the title of the figure followed by `_fit.csv`.

The file has no lines that start with `#`. It holds a header row and then the data rows. A curve that does not exist is written as nan.

## Messages

| Message | Meaning |
|---|---|
| No warnings. | The review of the fit found nothing to report. |
| Copied | The report is on the clipboard. |
| Fit Figure Exported | The figure file was written. |
| Fit Data Exported | The data file was written. |
| Fit Figure Export Failed | The figure file could not be written. Check the folder and the file name. |
| Fit Data Export Failed | The data file could not be written. Check the folder and the file name. |