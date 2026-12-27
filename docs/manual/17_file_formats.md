# File formats

This chapter describes the files that SpectraMap reads and the files that it writes.

## Spectra for the 1D Plotter

A 1D spectrum is a table of two columns: X first, then Y. SpectraMap reads these file types.

| Type | Extensions |
|---|---|
| Text | `.csv`, `.txt`, `.dat`, `.tsv` and `.asc` |
| Excel, for X and Y in separate files | `.xlsx`, `.xls` and `.xlsm` |

The dialog of **Import Data** lists the text types `.csv`, `.txt`, `.dat` and `.tsv`. Excel files can be used in **Import Separate X + Y**, where each Excel file must hold exactly one column of numbers. The command line does not read Excel files. Its loader answers them with the message "Excel files are not supported yet. Please export the sheet as CSV or TXT first."

When you import two separate files, SpectraMap reads the first sheet of an Excel file. A file with the extension `.asc` is read like a text file.

### Text files

SpectraMap finds the layout of a text file by itself, from a sample of its first lines.

- **Delimiter.** It detects tabs, semicolons, commas and whitespace. A delimiter is accepted when most lines split into the same number of columns and the cells below the first line are numbers.
- **Decimal comma.** A decimal comma is recognised when the comma is not the delimiter.
- **Header line.** A first line that is not numeric is taken as the header. Its column names become the axis labels. The example file `examples/synthetic/pl_1d/hbn_mos2_hbn_on_sio2.csv` starts like this.

```text
Energy (eV),PL intensity (counts)
1.5,32.898447
1.501,7.7157884
1.502,22.089159
```

- **Encoding.** SpectraMap tries UTF-16 (with or without a byte-order mark), then UTF-8, then Windows-1252, and falls back to Latin-1. A file with the sign µ in a single-byte code page is therefore read correctly.

With the command line you choose the columns with `--x-column` and `--y-column`. A column is given by its position, counting from 0, or by its name.

In the windows, **Import Data** asks which columns to use in the dialogs **Select X Column** and **Select Y Column**. A file with fewer than two columns is refused with the message "The selected file must contain at least two columns."

If the first line is numeric, the file has no header line, and the columns are called Column 1, Column 2 and so on in the dialogs **Select X Column** and **Select Y Column**. An empty name in a header line is replaced in the same way.

### X and Y in two files

Some instruments write the X values and the Y values to two files, each with one value on every line. Use **Import Separate X + Y** for such a pair. The two files must hold the same number of values. The folder `examples/experimental/pl_1d/mos2` holds an example pair: `mos2_pl_x.txt` and `mos2_pl_y.txt`.

### Pasted values

The dialog **Paste Data** has a table with two columns, X and Y. You can type values or paste them with Ctrl+V. A pasted line may be split by a tab, semicolon, comma or space. Empty rows are ignored. At least 3 points are needed.

## Maps for the 2D Map Plotter

A map consists of three text files.

| File | Content |
|---|---|
| The header file | The size of the map and its units, as lines of the form `Name = value`. |
| The X-axis file | The spectral axis: one value on each line. The number of lines is the value of `SizeGraph`. |
| The Y-data file | The intensities: one value on each line, for all spectra. |

SpectraMap finds the three files in a folder by their content, not by their names. The header is recognised by the names `SizeX`, `SizeY`, `SizeGraph`, `ScanWidth` and `ScanHeight`. If no such file exists, the program reports that no header file was found.

### The header file

The file starts with a comment line and the marker `[Header]`. Then follow lines such as these.

<!-- HEADER examples/experimental/raman_map_2d/mos2_on_sio2/mos2_on_sio2_header.txt -->

| Name | Meaning |
|---|---|
| `SizeX` | The number of pixels along X, the number of columns. |
| `SizeY` | The number of pixels along Y, the number of rows. |
| `SizeGraph` | The number of spectral points in each spectrum. |
| `ScanUnit` | The unit of the positions on the sample, for example µm. |
| `ScanWidth` | The width of the scanned area. |
| `ScanHeight` | The height of the scanned area. |
| `ScanOriginX` | The X position of the origin of the scan. |
| `ScanOriginY` | The Y position of the origin of the scan. |
| `ScanOriginZ` | The Z position of the origin of the scan. |
| `XAxisUnit` | The unit of the spectral axis, for example rel. 1/cm. |
| `DataUnit` | The unit of the intensities, for example CCD cts. |

`SizeX`, `SizeY` and `SizeGraph` are whole numbers. The scan sizes and the origin are numbers. All the names in the table are required. Some files also have a line `GraphName`, a name for the map. SpectraMap does not need it. The sign µ in the unit may be stored in UTF-8 or in a single-byte code page; both are read.



### The data files

The X-axis file holds `SizeGraph` values. For the 30 × 30 PL map of the examples, with 1024 points per spectrum, the Y-data file has 30 × 30 × 1024 = 921 600 lines.

The Y-data file can be stored in two orders. In the order `spectrum_per_pixel`, each pixel contributes one complete spectrum before the next pixel follows, and the pixels follow row by row. In the order `spectral_point_per_scan`, all pixels of the first spectral point come first, then all pixels of the second spectral point, and so on. The command-line option `--ordering` selects the order. The default is `spectrum_per_pixel`.

The windows read the Y-data file in the order `spectrum_per_pixel`. To read the other order, use the command-line option `--ordering`.

## Files that SpectraMap writes

| Export | File | Where it is described |
|---|---|---|
| 1D Plotter, **Export Data CSV...** | The raw data and the results that exist | [Export](05_1d_plotter.md#export) |
| 1D Plotter, **Export Peaks CSV** | The detected peak positions, with a line `# Detected peaks: N` | [Peak Detection](05_1d_plotter.md#peak-detection) |
| ROI Peak Fit Results, **Export Fit Data CSV...** | The displayed curves | [Export](06_fit_results_window.md#export) |
| ROI Deconvolution Workbench, **Export Fit CSV...** | The fit metadata, then the original and fitted curves | [The ROI Deconvolution Workbench](07_deconvolution_workbench.md#the-roi-deconvolution-workbench) |
| Heat-map editor, **Export complete data CSV...** | One row for each pixel and peak | [Files that map2d writes](15_command_line.md#map2d-fit-a-map) |
| Selected pixel spectrum | The zoomed spectrum or the full spectrum of the ROI, with metadata | [Saving and exporting](10_pixel_window.md#saving-and-exporting) |
| Overlay Plot, **Export CSV** | The visible spectra | [Export](12_overlay_plot.md#export) |
| `spectramap-cli` | Curves, peaks, summary, fit map and figures | [The command line](15_command_line.md) |

Most CSV files written by SpectraMap begin with lines that start with `#`. The curves file of the window ROI Peak Fit Results does not. Those lines have the form `# Key: value`, except in the files of the workbench, which use `# Key,value`. The curves file of the command line starts with the application, the time of the export, the dataset, the number of points, the axis labels and the X range. The peaks file starts with the application and its version, the time of the export, the dataset, the ROI, the model, the fit baseline and the peak direction. The map table starts with a title line and the metadata of the acquisition. A program that reads the tables must skip these lines. Several exports of the windows (the 1D data, the map table and the pixel spectra) are written as UTF-8 with a byte-order mark. In Python with pandas, pass the options `comment` and `encoding`, as in this example:

```python
import pandas as pd

table = pd.read_csv("results/mos2_on_sio2_peaks.csv", comment="#", encoding="utf-8-sig")
```

The header lines of the files that the windows write are these.

| File | Header lines |
|---|---|
| Data CSV of the 1D Plotter | Application, Exported, Dataset, Points, X label, Y label and X range, then ROI, Baseline correction and Fitted peaks when they exist, and last Columns. |
| Overlay CSV | Application, Exported, Overlay mode, Spectra, X label, Y label, Data shown, Normalization and Offset x height, then one line for each spectrum with its row, column and position. |
| Spectrum files of the pixel window | Blocks that describe the input dataset, the three source files, the selected pixel, the selected peak and its fit, and the meaning of the columns. |
| CSV of the workbench | A title, then the model, the peak direction, the mode, the baseline, the seeding, the ROI, the labels, the fit status, the statistics, the recommendation and the properties of the peaks. |
| Curves file of the window ROI Peak Fit Results | None. The file holds a header row and the data. |