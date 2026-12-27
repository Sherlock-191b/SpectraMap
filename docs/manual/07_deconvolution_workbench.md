# The ROI Deconvolution Workbench

The window **ROI Deconvolution Workbench** separates overlapping peaks in the region that you selected in the 1D Plotter. It has two modes. In the automatic mode, SpectraMap fits one to five peaks, compares the models and recommends one. In the manual mode, you choose the number of peaks. You open the window with **Open ROI Deconvolution...** in the group **Deconvolution** of the 1D Plotter, which needs a selected region (see [Deconvolution](05_1d_plotter.md#deconvolution)).

The workbench has its own settings. They do not depend on the group **ROI Peak Fitting** of the 1D Plotter.

## The window

- **The plot** at the top shows the data of the region and, after a run, the fit.
- **The control column** holds the groups **Selected ROI**, **Deconvolution Settings**, **Actions**, a status line and **Plot Appearance & Export**.
- **The results panels** at the bottom are **Peak Parameters**, **Model Comparison** and **Diagnostics**.

![The ROI Deconvolution Workbench after an automatic comparison](images/07_01_workbench_three_panels.png)

*Figure 7.1. The ROI Deconvolution Workbench after an automatic comparison. Red: the plot. Yellow: the settings and the actions. Green: the three result panels. The spectrum is an example with the wavelength in nm.*

The group **Selected ROI** shows the range of the ROI and the number of data points in it.

## Deconvolution Settings

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Mode:** | Automatic comparison of one to five peaks, or a fit with the number you choose. | Auto Select 1–5 Peaks | Auto Select 1–5 Peaks, Manual Peak Count |
| **Peak model:** | The line shape of every peak. | Lorentzian | Lorentzian, Gaussian, Pseudo-Voigt |
| **Fit baseline:** | A local baseline that is fitted together with the peaks. | Constant | None, Constant, Linear |
| **Peak direction:** | Which way peaks may point. | Positive only | Positive only, Negative only, Positive and negative |
| **Peak count:** | The number of peaks for a manual run. Switched off in the automatic mode. | 2 | 1 to 5 |
| **Seeding:** | Where the starting values come from. Available in the manual mode. | Auto | Auto, Manual |

**Positive only** means that peaks rise above the baseline. **Negative only** means that dips fall below the baseline. **Positive and negative** allows both.

With **Seeding:** **Manual**, a table appears with one row for each peak and the columns **Center**, **Height**, **FWHM** and **Mixing**. Edit the starting values, or click the plot after **Pick Centers on Preview** to set the centres one row at a time; click the button again to finish. Tick a cell to hold that value fixed. Leave a height, a FWHM or a mixing value blank and it is estimated automatically. The table refills when you change the number of peaks or the direction.

| Control | Effect |
|---|---|
| **Fill Automatically** | Fills the seed table with the automatic starting values. |
| **Pick Centers on Preview** | Lets you click the plot to set the centre of the selected row. The selection then moves to the next row. |

The seed values are checked before the run. If they cannot be used, the dialog **Manual Seeding** explains why.

## Actions

The first two buttons change their captions with the mode.

| Control | Effect |
|---|---|
| **Run Automatic Comparison** | In the automatic mode: fits one to five peaks and recommends a model. |
| **Run Manual Deconvolution** | In the manual mode: fits the number of peaks you chose. |
| **Accept Recommended Result** | In the automatic mode: hands the recommended fit to the 1D Plotter. |
| **Accept Result in Main Plotter** | In the manual mode: hands the fit to the 1D Plotter. |
| **Clear Deconvolution** | Clears the fit from the window without closing it. |
| **Close** | Closes the window. A running fit is stopped cleanly. |

Both accept buttons are switched off until a run has finished, and after a failed run. While a run is going, a progress window **Deconvolution** with the text "Running deconvolution..." has a **Cancel** button. After you cancel, the status line reads "Cancelling after the current fit finishes...", and then "Deconvolution cancelled. The previous result was kept." Several automatic starting points are tested in every run.

### How the automatic mode decides

The status line explains it. Automatic mode fits one through five peaks, then adds peaks one at a time. A peak is accepted only if it improves the BIC, is significant against the estimated noise, is separable from its neighbours, and removes most of the remaining misfit. The selection stops at the first count that fails. The last accepted model is recommended, and the table shows why each rejected model was rejected.

The numerical limits of the automatic mode are listed in [How the automatic peak count decides](16_understanding_results.md#how-the-automatic-peak-count-decides).

## Results panels

| Control | Shows |
|---|---|
| **Peak Parameters** | The position, height, FWHM, area and, for Pseudo-Voigt, the mixing of each peak, with uncertainties. |
| **Model Comparison** | One row for each tested number of peaks. |
| **Diagnostics** | Residual diagnostics and a summary of the confidence in the fit. |

The table **Model Comparison** has these columns:

| Column | Meaning |
|---|---|
| **Peaks** | The number of peaks of the model. |
| **Status** | Whether the model is valid and recommended, or why it was rejected. |
| **R²** | The R squared of the fit. |
| **Adj. R²** | R squared adjusted for the number of parameters. |
| **RSS** | The residual sum of squares. |
| **Norm. RSS** | The residual sum of squares divided by the sum of squares of the data. |
| **Reduced χ²** | The residual sum of squares divided by the degrees of freedom. |
| **AIC** | The Akaike information criterion. |
| **AICc** | The AIC corrected for small samples. |
| **BIC** | The Bayesian information criterion. |
| **ΔBIC** | The BIC difference that the BIC test uses: an added peak needs an improvement of at least 10. |
| **F-test p** | The p-value of the F-test that compares the model with a smaller one. |
| **Valid Peaks** | How many components passed the validity tests. |
| **Warnings** | The number of warnings of the model. |
| **Unresolved pairs** | Pairs of components that are too close together to separate. |

Select cells and press Ctrl+C to copy them as tab-separated text.

Below the table, a recommendation says which model is recommended and why. A confidence line summarises the result, for example that the recommended model is the simplest valid one, and that the residuals should be reviewed if a hidden shoulder is expected.

The Status column and the confidence line are described in [How the automatic peak count decides](16_understanding_results.md#how-the-automatic-peak-count-decides).

The recommendation starts with the word Recommendation, then VALID or PROVISIONAL in brackets and the number of peaks. It is followed by the selection note, the BIC of the model, "Valid components = 2 of 2", the improvement of BIC over the simpler model, and a line "Next best model" that gives the BIC of the next best valid model relative to the recommendation, or says "Next best model: none passes the validity checks." When no fully valid candidate exists, the word VALID is replaced by PROVISIONAL.

The column **ΔBIC** is the improvement of BIC over the simpler model. The column **F-test p** is the p-value of the F-test of the model against the model with one peak fewer. The columns **Warnings** and **Unresolved pairs** hold counts. A fit that failed shows Failed in the column **Status**.

The panel **Diagnostics** shows a line about the confidence in the fit, then the warnings of the fit, a message about structure that is left in the residual when there is one and, when peaks overlap, a block Peak overlap: with one line for each pair, for example P1–P2, with its overlap ratio and its level.

> **Warning.** A lower BIC does not prove that a peak exists. The tests above keep out most extra peaks, but they assume that the line shape is right. If the true line shape differs from the model, SpectraMap can add a second peak to compensate. When two components of similar width lie within about 0.7 linewidths of each other, repeat the fit with the Pseudo-Voigt model and compare.

## Plot Appearance & Export

This group works after a run. It changes only the preview.

### Title

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Text:** | The title. | | Any text |
| **Size:** | The font size. | | 6 to 48 |
| **Bold** | Makes the title bold. | | On or off |
| **Choose Title Color** | Opens a colour dialog. | | |

### Legend

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Show legend** | Shows the legend. | On | On or off |
| **Position:** | Where the legend sits. | | Best, Upper right, Upper left, Lower right, Lower left, Center right, Center left, Upper center, Lower center |
| **Font size:** | The font size. | 9 | 6 to 24 |
| **Bold legend text** | Makes the legend text bold. | | On or off |

### Axis Labels and Numbers

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **X label:** | The label of the X axis. | | Any text, or a preset |
| **Y label:** | The label of the Y axis. | | Any text, or a preset |
| **Label size:** | The font size of the labels. | | 6 to 36 |
| **Bold axis labels** | Makes the labels bold. | | On or off |
| **Number size:** | The font size of the tick numbers. | | 6 to 30 |
| **Bold axis numbers** | Makes the tick numbers bold. | | On or off |
| **Frame thickness:** | The width of the frame, in points. | | 0 to 8 |

A preset changes the label text only; it does not convert the plotted data or the units.

### Curves

The group **Curves** has one row for each curve that the preview can draw: the data, the total fit, the baseline, the residual and the peaks. Every row has the same controls.

| Control | Effect |
|---|---|
| **Show** | Shows or hides the curve. |
| **Choose color** | Opens a colour dialog; **Color:** shows the choice. |
| **Width:** | The line width. |
| **Line:** | The line style. |
| **Data style:** | For the data curve: **Line only**, **Points** or **Line + points**. |


The appearance controls are compared in [Figure appearance](14_common_tools.md#figure-appearance), and the view and fill controls are described in [View and fill](14_common_tools.md#view-and-fill).

### Export

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Image DPI:** | The resolution of the exported image. | 300 | 72 to 1200 in steps of 50 |
| **Export Preview Image...** | Saves the preview. The formats are PNG, JPEG, TIFF, PDF and SVG. The suggested name is `deconvolution_preview.png`. | | |
| **Export Fit CSV...** | Saves the fit settings, followed by the original and the fitted curves. The suggested name is `deconvolution_fit.csv`. | | |

Both exports need a finished run. Without one, the message "No Fit Available" asks you to run the deconvolution first. After the export, the dialog "Image Exported" or "CSV Exported" confirms it.

## Messages

| Message | Meaning |
|---|---|
| Choose automatic or manual mode, then run deconvolution. | The window is ready. |
| Click the preview to set peak centers, one row at a time. Click the button again to finish. | The mode **Pick Centers on Preview** is on. |
| Running deconvolution... | A fit is running. |
| Deconvolution completed successfully. | The run finished. You can accept the result. |
| Deconvolution failed: ... | The fit failed. The message gives the reason, and a dialog "Deconvolution Failed" repeats it. |
| Deconvolution cancelled. The previous result was kept. | You cancelled the run. |
| Deconvolution cleared. | **Clear Deconvolution** emptied the window. |
| Fit accepted in the main plotter. | The result is now the fit of the 1D Plotter. |