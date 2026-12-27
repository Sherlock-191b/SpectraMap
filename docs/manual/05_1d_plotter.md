# The 1D Plotter

The 1D Plotter is the workspace for a single spectrum. You import an X-Y table, select a region of interest (ROI), correct the baseline, find peaks, fit them and export the results. Everything you do is recorded as a step that you can undo.

This chapter describes the window group by group. The tutorial in [Tutorial: your first 1D fit](03_tutorial_1d.md#tutorial-your-first-1d-fit) shows the whole sequence on an example.

## The window

The window has three parts.

- **The control column** on the left holds ten groups, from top to bottom: **Project**, **Import Data**, **ROI**, **ROI Peak Fitting**, **Deconvolution**, **Peak Detection**, **Baseline Correction**, **Plot Settings**, **Plot view and fill** and **Export**. The column scrolls. The sections of this chapter follow a typical session, so their order differs from the order on the screen.
- **The plot** on the right shows the spectrum and everything you derive from it: the baseline, the corrected data, the ROI, the detected peaks, the fit, its components and the residual. A vertical toolbar with the buttons **Zoom**, **Back**, **Fit**, **Inspect** and **Pick** sits at the right edge of the plot, and a readout for the inspect tool sits below it.
- **The workflow history** is hidden at first. The button **Workflow History** shows and hides it.

Three more windows open from the 1D Plotter: the dialog **Paste Data**, the window **ROI Peak Fit Results** and the window **ROI Deconvolution Workbench**.

![The 1D Plotter after a fit](images/05_01_1d_with_fit_history.png)

*Figure 5.1. The 1D Plotter after a fit. Yellow: the settings of the ROI and of the fit. Red: the Workflow History panel.*


The toolbar buttons are described in [Plot toolbar](14_common_tools.md#plot-toolbar). The two windows that open from this one are described in [The ROI Peak Fit Results window](06_fit_results_window.md#the-roi-peak-fit-results-window) and [The ROI Deconvolution Workbench](07_deconvolution_workbench.md#the-roi-deconvolution-workbench).

Before you import data, most buttons are switched off. They switch on when a spectrum is loaded, and a few switch on later: **Clear Fit** after a fit, **Export Peaks CSV** after a detection, **Clear ROI** and **Open ROI Deconvolution...** when a region is selected.

## Project

The group **Project** shows what is loaded. It has no controls.

| Control | Shows |
|---|---|
| **Dataset:** | The name of the data: the file name without its extension. |
| **Data points:** | The number of points. |
| **X range:** | The lowest and highest X value, with the unit if the file gives one. |
| **Y range:** | The lowest and highest Y value, with the unit if the file gives one. |
| **Status:** | The last thing that happened, for example `Ready to import X-Y data.` before the first import. |

## Import Data

The group **Import Data** has three ways to bring a spectrum in. A short text in the group repeats the choice: use **Import Data** for a file that holds both X and Y columns, **Import Separate X + Y** when X and Y are in two different single-column files, and **Paste Data** to type or paste values into a grid.

| Control | What it does |
|---|---|
| **Import Data** | Reads a file with an X column and a Y column. |
| **Import Separate X + Y** | Reads X from one file and Y from another. |
| **Paste Data** | Opens a grid where you type or paste the values. |

A new import starts a new analysis session: the ROI, the baseline, the detected peaks and the fit of the previous data are cleared.

### Import one file

1. Click **Import Data**. The dialog **Import 1D X-Y Data** opens.
2. Choose a file. The dialog lists CSV, TXT, DAT and TSV files; choose the filter All files to see others.
3. The dialogs **Select X Column** and **Select Y Column** ask which columns to use. The first column is offered for X and the second for Y.

SpectraMap works out the layout by itself:

- **Separator:** tab, semicolon, spaces or comma. A decimal comma, as in `1,5`, is understood when the comma is not the separator.
- **Header row:** a first line that holds text instead of numbers is read as the header, and the column names are offered in the dialogs.
- **Order:** the table is sorted by X.
- **Repeated X values:** if the same X value occurs more than once, the dialog **Repeated X Values** appears. Repeated values usually mean a damaged or concatenated file. You can average the Y values at repeated X, or cancel and look at the file.

The axis labels of the plot are set from the imported data.

The message of the dialog reads "The x values contain 3 repeated value(s). Cancel the import, or average the y values at each repeated x." with the number of repeated values of your file.



### Import Separate X + Y

Use this when the X values and the Y values are stored in two files with one value per row, as some spectrometers export them.

1. Click **Import Separate X + Y**.
2. Choose the X file in the dialog **Select X Values File**, then the Y file in **Select Y Values File**.

The files can be text files or Excel files (`.xlsx`, `.xls`, `.xlsm`). Each file must hold exactly one column of numbers. Export a table with several columns as CSV and use **Import Data**. The measured PL spectra in `examples/experimental/pl_1d/` are stored this way.

If the two files hold a different number of values, the message reads "The X and Y files must contain the same number of numeric values." It then gives the number of values of each file.

### Paste Data

1. Click **Paste Data**. The dialog **Paste Data** opens with an empty grid with the columns **X** and **Y**.
2. Type values or paste them with Ctrl+V. Paste X and Y together as two columns, or click the first cell of a column and paste that column alone. Empty rows are ignored.
3. Click **Use Data** to import, or **Clear** to empty the grid.

The grid starts with 200 rows and grows by 100 rows as you need more. Pasted text can be separated by tabs, semicolons, commas or spaces. At least three points are needed.

## ROI

The region of interest limits the baseline, the peak detection and the fit to part of the spectrum. The group **ROI** has these controls.

| Control | Effect |
|---|---|
| **Start:** | The left boundary of the region. Changing the value moves the left vertical line on the plot. |
| **End:** | The right boundary of the region. Changing the value moves the right vertical line on the plot. |
| **Clear ROI** | Removes the region. The current zoom is kept. |

You set a region in two ways, and both stay in step:

- Type the values in **Start:** and **End:** and press Enter or click in another field.
- Drag the two vertical lines on the plot. The mouse pointer changes to a resize arrow when it is close to a line.

Before you import data, a hint reads "Import data, then drag the ROI boundaries on the plot or enter Start and End values." After the import, and before you set a region, it reads "Enter Start and End values to create an ROI, or drag ROI boundaries on the plot." Afterwards it reads "Drag the vertical boundaries or edit Start and End to adjust the selected ROI." Without a region, the fit uses the whole spectrum and **Open ROI Deconvolution...** stays switched off.

## Plot Settings

The group **Plot Settings** changes how the 1D plot looks. It never changes the data, and every change is drawn at once.

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Plot type:** | How the data is drawn. | Line | Line, Scatter, Line + Scatter |
| **Title:** | The title above the plot. | Empty | Any text |
| **X label:** | The label of the X axis. | X, then set from the data | Any text, or a preset |
| **Y label:** | The label of the Y axis. | Y, then set from the data | Any text, or a preset |
| **Line color:** | The colour of the line. | Black | Any colour, chosen in a colour dialog |
| **Line width:** | The width of the line. | 1.5 | 0.1 to 20 |
| **Marker color:** | The colour of the markers. | Black | Any colour |
| **Marker size:** | The size of the markers. | 4.0 | 1 to 50 |
| **Show grid** | Draws a grid. | Off | On or off |
| **Show legend** | Shows the legend. | On | On or off |

The two label fields are lists that you can also type into. The presets for X are X, Raman shift (cm⁻¹), Wavenumber (cm⁻¹), Wavelength (nm), Wavelength (µm), Photon energy (eV), Energy (eV), Energy (meV), Frequency (THz), Frequency (Hz), Time (s), Distance (µm), Distance (mm) and Raman shift (cm$^{-1}$), the same label written as math text. The presets for Y are Y, Intensity (a.u.), Intensity (arb. units), Intensity (counts), Intensity (counts/s), Intensity (cps), Normalized intensity, Relative intensity, Raman intensity (a.u.), Raman intensity (counts), Signal (a.u.), Absorbance (a.u.), Transmittance (%) and Reflectance (%).

> **Note.** A preset changes the text of the label only. It does not convert the plotted data or the units.

You can write mathematical text between dollar signs, for example `cm$^{-1}$`, `CO$_2$` or `$\lambda$ (nm)`.

For the example file of the tutorial, the labels are Raman shift (cm-1) and Intensity (counts), the labels in the header of the file.
Which windows have which figure controls is listed in [Figure appearance](14_common_tools.md#figure-appearance).

## Plot view and fill

The group **Plot view and fill** chooses which layers of the fit the plot shows and whether the area under them is shaded. It changes only the picture, never the data or the fit.

| Control | Effect | Default | Choices |
|---|---|---|---|
| **Show:** | The layers of the plot. | Original data + fit | Original data, Original data + fit, Original data + fit + components |
| **Fill:** | Which curves are shaded down to the baseline. Available when a fit is shown. | Off | Off, Components, Total fit, Both |
| **Opacity:** | How opaque the shading is. Available when a fill is chosen. | 0.25 | 0.05 to 1.00 |

**Original data** shows the measured spectrum only. **Original data + fit** adds the total fit, and **Original data + fit + components** adds each peak. **Components** shades each peak down to the baseline, **Total fit** shades the whole fitted curve down to the baseline, and **Both** shades the total fit lightly with the components on top. In a view without components, any fill shades the total fit.

## Baseline Correction

A baseline correction removes a smooth background from the whole spectrum or from the ROI. It is optional: the peak fit can also fit a local baseline together with the peaks (see [ROI Peak Fitting](#roi-peak-fitting)).

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Method:** | The kind of baseline. | None | None, Linear, Polynomial, ALS |
| **Apply to:** | Which part of the data the baseline is estimated from. | Full Dataset | Full Dataset, Selected ROI |
| **Polynomial degree:** | The degree of the polynomial. Shown for Polynomial. | 2 | 1 to 12 |
| **ALS lambda:** | The smoothness of the baseline: larger values give a stiffer curve. Shown for ALS. | 1000000 | 1 to 10¹² |
| **ALS asymmetry:** | The weight of points above the baseline: small values keep the baseline below the peaks. Shown for ALS. | 0.01 | 0.0001 to 0.9999 |
| **ALS iterations:** | The number of passes of the algorithm. Shown for ALS. | 10 | 1 to 100 |
| **Preview Baseline** | Draws the baseline on the plot without applying it. | | |
| **Apply Baseline** | Applies the baseline: the corrected data is computed and kept. | | |
| **Reset Baseline** | Removes the applied baseline. | | |

The steps are: choose a method, click **Preview Baseline** to see the curve on the plot, change the settings until the curve follows the background, then click **Apply Baseline**. A preview leaves no trace in the history; **Apply Baseline** and **Reset Baseline** can both be undone.

ALS is the asymmetric least-squares method. The same method is called AsLS on the command line.

The **Linear** baseline is a straight line through the averages of a few samples at each end of the region where it is applied.



## Peak Detection

The group **Peak Detection** finds the positions of peaks. It does not fit any peak function: for that, use [ROI Peak Fitting](#roi-peak-fitting).

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Detect in:** | The part of the data that is searched. | Full Dataset | Full Dataset, Selected ROI |
| **Minimum Height** | A slider. It ignores peaks lower than this. The hint under it reads "Small bumps" to "Tall spikes", and the value reads "Automatic / no minimum" at 0. | 0 | 0 to 1000 |
| **Distance Between Peaks** | A slider. It requires this spacing between peaks. The hint under it reads "Very close together" to "Far apart". | 1 | 1 to 100 |
| **Ignore sharp single-point noise spikes** | Skips one-point spikes. | | |
| **Detect Peaks** | Runs the detection. | | |
| **Clear Peaks** | Removes the markers. This can be undone. | | |
| **Export Peaks CSV** | Saves the detected peaks. Available when peaks were found. | | |

After a detection, a label reads "Detected N peak(s)", the coordinates are listed as pairs of X and Y, and the markers with their labels are drawn on the plot. Before one, the labels read "No peaks detected." and "Peak coordinates will appear here."


The file of the detected peaks has the columns Peak, Index, X Position, Y Position, Prominence and Estimated FWHM.

## ROI Peak Fitting

The group **ROI Peak Fitting** fits peaks in the selected region. If no region is selected, the whole spectrum is fitted. It is independent of the deconvolution workbench, which has its own settings.

| Control | Effect | Default | Range or choices |
|---|---|---|---|
| **Peak model:** | The line shape of every peak. | Lorentzian | Lorentzian, Gaussian, Pseudo-Voigt |
| **Fit input:** | The data that is fitted. | Raw ROI data | Raw ROI data, Baseline-corrected ROI data |
| **Fit baseline:** | A local baseline that is fitted together with the peaks. | Constant | Linear, Constant, None |
| **Number of peaks:** | How many peaks to fit. | 1 | 1 to 5 |
| **Seeding:** | Where the starting values come from. | Auto | Auto, Manual |
| **Fill Automatically** | Fills the seed table with the automatic starting values. Shown for Manual seeding. | | |
| **Pick Centers on Preview** | Lets you click the plot to set the centres of the peaks. Shown for Manual seeding. | | |
| **Run ROI Fit** | Fits the peaks. | | |
| **Clear Fit** | Removes the fit. This can be undone. | | |

**Raw ROI data** fits a local baseline directly to the original signal. **Baseline-corrected ROI data** uses the baseline correction that you applied in the group **Baseline Correction** first.

With **Seeding:** **Auto**, the starting centres are taken from the strongest local peaks. With **Manual**, a table appears with one row for each peak and the columns **Center**, **Height**, **FWHM** and **Mixing**. Edit the starting values, or click the plot after **Pick Centers on Preview** to set the centres one row at a time; click the button again to finish. Tick a cell to hold that value fixed in the fit. Leave a height, a FWHM or a mixing value blank and it is estimated automatically. **Mixing** is used only by the Pseudo-Voigt model: it is the Lorentzian fraction, from 0 to 1.

When the fit has run, the window **ROI Peak Fit Results** shows the peak table, the statistics and any warnings, and the plot shows the fit, its components and the residual.

The window that shows the result is described in [The ROI Peak Fit Results window](06_fit_results_window.md#the-roi-peak-fit-results-window).


## Deconvolution

The group **Deconvolution** has one button, **Open ROI Deconvolution...**. It opens the window **ROI Deconvolution Workbench**, where you can compare fits with one to five peaks or fit a chosen number, with more options than the quick fit above. The button is available only when a region is selected. Until then, a label in the group reads "Select an ROI on the main plot first." When you accept a result in the workbench, it is handed back to the 1D Plotter as a fit.

The workbench is described in [The ROI Deconvolution Workbench](07_deconvolution_workbench.md#the-roi-deconvolution-workbench).
Accepting a deconvolution result is a step in the workflow history, so **Undo** takes it back.

## Export

The group **Export** has two buttons. The third export, of detected peaks, is in the group **Peak Detection**.

| Control | Effect |
|---|---|
| **Export Data CSV...** | Saves the raw data and everything derived from it that is available (baseline, corrected data, fit) as a CSV file, with lines at the top that describe the dataset and the analysis. |
| **Export Figure...** | Saves the plot as an image. The formats are PNG, TIFF, PDF, SVG and EPS. |
| **Export Peaks CSV** | Saves the detected peaks, with the dataset described at the top. |

The suggested name of the data file is the name of the dataset followed by `_1d_export.csv`.

The file starts with lines of the form `# Key: value`: Application, Exported, Dataset, Points, X label, Y label and X range, then ROI, Baseline correction and Fitted peaks when they exist, and last Columns, which lists the names of the columns. The columns are the X and Y values, named like the labels of the data, then Estimated Baseline and Baseline Corrected when a baseline was applied, and the columns of the fit when a fit exists.

The figure shows the plot as it looks at that moment, including the zoom and the plot settings. The result window of the fit has its own figure and CSV export, and so has the deconvolution workbench.

## Workflow History

The button **Workflow History**, which shows an arrow in front of its name, shows or hides the history panel. The panel lists the steps of the analysis, and the current one is marked. It has two buttons.

| Control | Effect |
|---|---|
| **Undo** | Goes back to the previous step. |
| **Redo** | Goes forward again. |

The steps are importing data, selecting or clearing the ROI, applying or resetting a baseline, detecting peaks, clearing the detected peaks, completing a peak fit, clearing the fit, and accepting a deconvolution result. Each can be undone. Previews and changes of the plot settings are not steps. A label under the buttons counts the steps, and reads "No workflow actions recorded." when there are none. The history of the analysis is also written to the summary file of a command-line run, as the list `processing_steps`.

Undo and Redo have no keyboard shortcuts; use the two buttons.



## Working with the plot

- **Move the ROI:** drag one of the two vertical lines. While you drag, the fields **Start:** and **End:** follow.
- **Zoom:** click **Zoom** and drag a rectangle on the plot. **Back** returns to the previous view, one step per click. **Fit** shows the full data range again.
- **Read a value:** click **Inspect**, then click the plot. The group **Coordinate inspection** shows the clicked X and Y and the nearest measured X and Y, and the button **Copy nearest sample** copies the sample.
- **Set a peak centre:** with manual seeding, **Pick** appears. Click it, then click the plot to set the centre of the selected row.

The four buttons are described in [Plot toolbar](14_common_tools.md#plot-toolbar).

## Messages

| Message | Meaning |
|---|---|
| Ready to import X-Y data. | Nothing is loaded yet. |
| No data loaded | The group **Project** is empty. |
| Select an ROI on the main plot first. | **Open ROI Deconvolution...** needs a region. |
| No peaks detected. | The detection has not run, or it found nothing. Lower the minimum height or the spacing. |
| Choose a method, preview it on the plot, then apply it to the analysis state. | The hint of the group **Baseline Correction**. |