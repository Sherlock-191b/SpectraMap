# The 2D Map Plotter

The 2D Map Plotter is the workspace for a spectral map: a grid of pixels with one spectrum in each. You import the three files of a map, calibrate the spectral axis of every pixel, choose a target peak, and fit that peak in every pixel. The result opens in the [heat-map editor](09_heatmap_editor.md#the-heat-map-editor).

This chapter describes the first window of that workflow. The tutorial in [Tutorial: your first map](04_tutorial_2d.md#tutorial-your-first-map) shows the whole sequence on an example.

The title bar of the window reads **SpectraMap: 2D Map Plotter**.

## The window

The window has two parts.

- **The workflow column** on the left is a scrolling column of nine numbered groups, from **1. Import** to **9. Deconvolution (separate workflow)**. Work through them from top to bottom. A status line in group 2 states what happens next; it reads "Import data to begin." at first.
- **The preview** on the right shows the representative spectrum. It has a vertical toolbar with the buttons **Zoom**, **Back**, **Fit** and **Inspect**, a group **Coordinate inspection** and a group **Representative grid**.

![The 2D Map Plotter with a map loaded](images/08_01_2d_map_loaded.png)

*Figure 8.1. The 2D Map Plotter with a map loaded. Red: the control column with the groups, and the toolbar. Yellow: the preview of the spectrum. Green: the representative grid.*

The groups switch on in order. Before data is loaded, only the import buttons work. When the files are valid, the groups 3, 4 and 7 switch on and the ROI fields are filled; **Detect peaks** and the other peak controls switch on with a region; **Generate heat map** switches on when the files are valid. A calibration or a target peak is optional.

## 1. Import

The group **1. Import** has two ways to load a map. A map is made of three files: a header file, an X-axis file and a Y-data file (see the chapter on file formats).

| Control | What it does |
|---|---|
| **Auto-detect from folder** | Asks for a folder and finds the three files in it by their content. |
| **Import files manually** | Shows three rows, one for each file, so that you can choose them yourself. |

### Auto-detect from folder

1. Click **Auto-detect from folder**.
2. In the dialog **Select data folder**, choose the folder that holds the three files.

A progress window **Auto Upload** with the text "Uploading data from folder..." is shown while SpectraMap reads the files. It recognises the files by what they contain, not by their names. If the assignment is not clear, the dialog **Review file assignment** asks you to confirm which file has which role. If the folder has no header file, the message reads "No header file was found. The header is a text file with SizeX, SizeY, SizeGraph, ScanWidth and ScanHeight lines."

### Import files manually

Click **Import files manually**. The label of the validation group reads "Select header, X-axis, and Y-data files", and the three rows are labelled **Header file**, **X-axis file** and **Y-data file**. Each has a button **Choose...** and a status that reads "Not selected" until you choose the file. Click each button and choose the file in the dialog that opens. When all three are chosen, SpectraMap checks them.

If the automatic detection cannot tell which file is which, the dialog Review file assignment says "Automatic detection produced an ambiguous assignment." and asks you to review the detected files in the import panel. Click Cancel to stop.



## 2. Dataset validation

The group **2. Dataset validation** shows whether the files fit together. It has no controls.

| Control | Shows |
|---|---|
| Validation text | The summary of the check. It reads "No dataset selected" before you load anything and "No validation results" after a reset. The rows of the three files in group 1 show the status of each file. |
| **Header information** | The values read from the header file: the size of the map, the number of spectral points, the scan size and the units. It reads "No dataset loaded" until then. |

If a file is wrong, for example when the number of spectra in the Y-data file does not match the size of the map, the status says what is wrong and the later groups stay switched off.

A successful check lists, for example, "Header dimensions and scan sizes are valid", "Scan width and height are not zero", "Pixels are square", "X-axis file has 521 values, matching SizeGraph" and "X-axis values are finite numeric values".

The group **Header information** shows the spatial size in pixels, the number of spectral points, the scan width and height with the scan unit, the scan origin X, Y and Z, the spectral unit and the intensity unit.

## 3. Representative spectrum

Peak detection, the ROI and the calibration range are set on one spectrum that stands for the whole map. The group **3. Representative spectrum** chooses it.

| Control | Effect | Default | Choices |
|---|---|---|---|
| **Source:** | Which spectrum is shown in the preview. The preview updates at once. | Median spectrum | Mean spectrum, Median spectrum, Selected pixel |

The median spectrum is less sensitive to a few bright or damaged pixels than the mean. To look at one pixel, click it in the **Representative grid**: the source changes to **Selected pixel** by itself.

## 4. ROI selection

The region of interest limits the peak detection and the fit to part of the spectral axis. The group has the same controls as in the 1D Plotter.

| Control | Effect |
|---|---|
| **Start:** | The left boundary. Changing the value moves the left vertical line on the plot. |
| **End:** | The right boundary. Changing the value moves the right vertical line on the plot. |
| **Clear ROI** | Removes the region. The calibration is kept, and so is the zoom. |

Both fields can take values between the lowest and the highest X of the spectrum. After a map is loaded they hold the values at 10 % and 90 % of that range, but no region is active until you press Enter or click in the other field, or drag the lines on the plot. Peaks that lie outside a new region are dropped, and the rest are renumbered.

## 5. Peak detection

The group **5. Peak detection** finds the candidate peaks of the representative spectrum inside the region. It works on the representative spectrum, not on every pixel.

| Control | Effect | Default | Range |
|---|---|---|---|
| **Prominence** | A slider for the minimum prominence of a peak. One step is a thousandth of the intensity range of the ROI. | 0 | 0 to 1000 |
| **Distance** | A slider for the minimum distance between two peaks, in points of the spectrum. | 1 | 1 to 200 |
| **Width** | A slider for the minimum width of a peak, in points of the spectrum. | 1 | 1 to 100 |
| **Detect peaks** | Runs the detection. | | |
| **Clear peaks** | Removes all candidates and the target. | | |
| **Add peak manually** | Switches on a mode in which a click on the preview adds a peak at that position. | | |

The detected peaks appear in a table.

| Column | Meaning |
|---|---|
| **Keep** | A checkbox. Peaks that you do not keep are not offered as the target. |
| **Peak** | The number of the peak. |
| **Position** | The X position of the peak. |
| **Intensity** | The intensity at that position. |
| **Remove** | A button that deletes the candidate. |

The slider **Prominence** sets the lowest prominence that a candidate needs, as a fraction of the intensity range of the spectrum in the ROI (the highest value minus the lowest value). It has 1000 steps from 0 to 1.

## 6. Target peak

The map is fitted for one target peak. The group **6. Target peak** has one control.

| Control | Effect |
|---|---|
| **Selected target:** | The peak to fit, chosen from the kept candidates. The entries read "Peak 1 (404.5)". |

The step is optional. If you choose no target, **Generate heat map** uses the strongest prominent peak in the region. If you need several peaks at once, use the separate deconvolution workflow in group 9.

## 7. Calibration

The spectral axis of a map can drift from pixel to pixel. A calibration shifts the axis of every pixel on its own, so that a reference line sits at its known position. The group **7. Calibration** sets it up.

| Control | Effect | Default | Choices |
|---|---|---|---|
| **Method:** | How the reference is found. | None / Raw relative axis | None / Raw relative axis, Rayleigh zero-reference, Known reference within a range |
| **Reference xmin** | The lower end of the range that holds the reference line. Shown for a range-based method. | | |
| **Reference xmax** | The upper end of that range. | | |
| **Known reference position** | The position where the line should be, for example 520.7 for silicon. | | |
| **Apply calibration** | Calibrates every pixel. | | |
| **Clear calibration** | Returns to the raw axis. | | |

While the calibration runs, a progress window is shown. Afterwards the label under the preview reads **Axis: calibrated** instead of **Axis: raw**, and the peak positions in the preview move with the axis. A pixel whose reference line cannot be found gets the status calibration unavailable.

The method **Rayleigh zero-reference** finds the reference band in the spectrum of each pixel and shifts the axis of that pixel by minus the position of the band, so that the band lies at zero. If you give a range, the band is searched inside it. Without a range, the strongest peak of the whole spectrum is used.

After a calibration, the status bar reads, for example, "Calibration applied to the full dataset: 192/192 pixels valid. Preview and peak positions updated; zoom preserved."

## 8. Peak model, baseline and heat map

| Control | Effect | Default | Choices |
|---|---|---|---|
| **Model:** | The line shape of the target peak. | Lorentzian | Lorentzian, Gaussian, Pseudo-Voigt |
| **Baseline:** | A local baseline that is fitted together with the peak in every pixel. | Constant | Constant, Linear, Polynomial degree 2 |
| **Generate heat map** | Fits the target in every pixel and opens the heat-map editor. | | |

**Generate heat map** is switched on when the files are valid. A status line below it shows exactly what the button will use: the target (chosen, or the strongest peak in the region), the calibration (or the raw axis) and the region. If no calibration is applied, the raw relative axis is used.

A progress window **Generating heat map** shows "Preparing fit..." and then the target and the calibration that are used. **Cancel** stops the run and returns you to this window with everything as it was.

The settings that are not on screen, such as the minimum R², the width of the fit window and the limit for the peak test, use the program defaults. They are listed in [Fit settings](15_command_line.md#fit-settings), and the command line can change them.



## 9. Deconvolution (separate workflow)

The group has one button, **Open deconvolution...**. It opens a window in which you define several overlapping components, fit them to the representative spectrum and then fit every pixel. It uses its own models and baseline, not the settings of group 8. The button is switched on when the files are valid. See [The 2D deconvolution window](13_deconvolution_2d.md#the-2d-deconvolution-window).

<!-- the 2D deconvolution window is linked above -->

## The preview

### Toolbar and coordinate inspection

Each button of the toolbar carries a small symbol in front of its name.

| Control | Effect |
|---|---|
| **Zoom** | Click, then drag a rectangle on the spectrum to zoom into it. |
| **Back** | Returns to the previous view, one step per click. |
| **Fit** | Shows the full data range again. |
| **Inspect** | Click, then click the spectrum to read the clicked position and the nearest measured sample. |

With **Inspect** on, the group **Coordinate inspection** shows four fields that you can select and copy: **Clicked X**, **Clicked Y**, **Nearest X** and **Nearest intensity**. The button **Copy nearest sample** puts the nearest sample on the clipboard as text, ready to paste into an ROI or reference field. The label **Axis: raw** or **Axis: calibrated** shows which axis the preview uses.

The ROI is drawn as two vertical lines with a shaded band. You can drag the lines with the mouse; the pointer changes to a resize arrow near a line. Zooming does not move the region.

The toolbar is described in [Plot toolbar](14_common_tools.md#plot-toolbar).

### Representative grid

The **Representative grid** is a small picture of the map with one cell for each pixel. Click a cell to select that pixel. The selected cell is highlighted, the preview shows its spectrum, and the source in group 3 changes to **Selected pixel**.

## Messages

| Message | Meaning |
|---|---|
| Import data to begin. | The workflow status before a map is loaded. |
| No dataset selected | Nothing is chosen yet. |
| Select header, X-axis, and Y-data files | You chose manual import and have not chosen the files yet. |
| No dataset loaded | The header information is empty. |
| Not selected | A file row has no file yet. |
| Axis: raw | The preview uses the axis of the file. |
| Axis: calibrated | A calibration is applied. |
| Uploading data from folder... | The automatic detection is running. |
| Preparing fit... | The fit of the map is starting. |