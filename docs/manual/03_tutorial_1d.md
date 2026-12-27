# Tutorial: your first 1D fit

In this tutorial you fit the two MoS2 lines of a synthetic Raman spectrum, let SpectraMap choose the number of peaks, and compare the result with the command line. It takes about ten minutes.

## Before you start

- SpectraMap is installed (see [Installation](02_installation.md#installation)).
- You have the example data. The file is `examples/synthetic/raman_1d/mos2_on_sio2.csv`: a synthetic Raman spectrum of MoS2 on SiO2/Si with 1401 points from 200 to 1600 cm⁻¹. It contains the silicon line and the two MoS2 lines, E2g near 384.5 cm⁻¹ and A1g near 404.5 cm⁻¹. The true parameters are in the file `mos2_on_sio2_truth.json` next to it.

## Open the 1D workspace

1. Start SpectraMap. The start window opens.
2. On the card **1D Plotter**, click **Open 1D Plotter**. The window **1D Plotter** opens: the controls are in a scrollable column on the left and the plot is on the right.

![The start window](images/03_01_start_window.png)

*Figure 3.1. The start window. Choose the 1D Plotter or the 2D Map Plotter.*

![The empty 1D Plotter](images/03_02_1d_plotter_empty.png)

*Figure 3.2. The empty 1D Plotter.*


## Import the spectrum

1. In the group **Import Data**, click **Import Data**.
2. Choose `mos2_on_sio2.csv`.
3. If SpectraMap asks which columns to use, choose the first column for X (**Select X Column**) and the second for Y (**Select Y Column**).

The group **Project** now shows the dataset name `mos2_on_sio2`, 1401 data points and an X range of 200 to 1600. The plot shows the whole spectrum: the silicon line near 520.7 cm⁻¹ and the two MoS2 lines near 384 and 404 cm⁻¹. A shaded band with two vertical lines is already drawn; you replace it in the next section.

![The 1D Plotter after the import](images/03_03_1d_after_import.png)

*Figure 3.3. The 1D Plotter after the import. The group Project shows the data set, and the plot shows the whole spectrum.*

## Select the region of interest

1. In the group **ROI**, type `365` in **Start:** and `425` in **End:**. Press Enter after each value, or click in the other field.
2. Two vertical lines and a shaded band now mark the region on the plot. You can also drag the lines with the mouse.

To remove the region, click **Clear ROI**. Without a region, the fit uses the whole spectrum.

![The region of interest from 365 to 425](images/03_04_1d_roi_selected.png)

*Figure 3.4. The region of interest from 365 to 425. The red box marks the group ROI with the values of Start and End.*

## Fit two peaks

In the group **ROI Peak Fitting**, check the settings in this table. All of them are the defaults except **Number of peaks:**, which you change to 2.

| Control | Set to |
|---|---|
| **Peak model:** | Lorentzian |
| **Fit input:** | Raw ROI data |
| **Fit baseline:** | Constant |
| **Number of peaks:** | 2 |
| **Seeding:** | Auto |

Click **Run ROI Fit**. The fit curve and the residual appear in the plot (to see the two components as well, choose the last entry of **Show:** in the group **Plot view and fill**), and the window **ROI Peak Fit Results** shows the peak table, the fit statistics and the warnings.

![The 1D Plotter after the two-peak fit](images/03_05_1d_fit_on_plot.png)

*Figure 3.5. The 1D Plotter after the two-peak fit. The red box marks the group ROI Peak Fitting.*

![The window ROI Peak Fit Results, as it opens after the fit](images/03_06_fit_results_window.png)

*Figure 3.6. The window ROI Peak Fit Results, as it opens after the fit.*



## Read the result

With the settings above, the report of the window shows the positions, widths, heights and areas below, without the numbers after ±. Those numbers are one standard deviation each. The command line at the end of this tutorial prints them.

| Quantity | Peak 1 | Peak 2 |
|---|---|---|
| Position (cm⁻¹) | 384.498 ± 0.013 | 404.509 ± 0.009 |
| FWHM (cm⁻¹) | 5.010 ± 0.043 | 5.455 ± 0.030 |
| Height | 397.2 | 604.9 |
| Area | 3125.8 | 5182.8 |

The fit statistics are R² = 0.99966, AIC = 135.4, BIC = 150.2, and there are no warnings. The Durbin-Watson value of this fit is 1.49. The command line writes it to the summary file. The true values of the synthetic spectrum are 384.5 and 404.5 cm⁻¹ for the positions and 5.0 and 5.5 cm⁻¹ for the widths. The fit recovers all four within about two standard deviations.

> **Note.** Your numbers should agree with the table to the digits shown. If they do not, check the region (365 to 425), the model (Lorentzian), the fit baseline (Constant), the fit input (Raw ROI data) and the number of peaks (2).

## Let SpectraMap choose the number of peaks

When you do not know how many peaks a region contains, let SpectraMap compare the models.

1. In the group **Deconvolution**, click **Open ROI Deconvolution...**. The button is available only when a region is selected.
2. In the window **ROI Deconvolution Workbench**, keep **Mode:** at **Auto Select 1–5 Peaks**, **Peak model:** at Lorentzian, **Fit baseline:** at Constant and **Peak direction:** at Positive only.
3. Click **Run Automatic Comparison**. SpectraMap fits one to five peaks, adds peaks one at a time and stops at the first count that fails its tests.
4. Read the **Model Comparison** table and the recommendation. The recommended model has two peaks. The three-peak model is rejected because it contains weak, edge, narrow or broad components.
5. Click **Accept Recommended Result**. The two-peak fit is handed to the 1D Plotter.

![The ROI Deconvolution Workbench, opened with the button of the group Deconvolution (red box)](images/03_07_workbench_automatic.png)

*Figure 3.7. The ROI Deconvolution Workbench, opened with the button of the group Deconvolution (red box). The spectrum in this picture is another example, with the wavelength in nm. For the region of this tutorial, the recommended model has two peaks.*

After you click **Accept Recommended Result**, the status line of the workbench reads "Fit accepted in the main plotter."

## Export the result

In the group **Export** of the 1D Plotter, click **Export Data CSV...** for the curves and **Export Figure...** for the figure. Choose the folder and the format in the dialog that opens.

The columns of the data file and the options of the figure are described in [The 1D Plotter](05_1d_plotter.md#the-1d-plotter).

## Check the result on the command line

The command line gives the same numbers, which is a good test of your installation:

```powershell
spectramap-cli fit1d examples/synthetic/raman_1d/mos2_on_sio2.csv --roi 365 425 --peaks 2 --output-dir results/raman --figure-format png
```

The report that it prints is:

```text
Dataset: mos2_on_sio2 (1401 points)
Region: 365 to 425
Model: Lorentzian, 2 peak(s), R squared 0.999661
  Peak 1: center 384.498 +/- 0.0129478, FWHM 5.01007 +/- 0.0429037, height 397.193, area 3125.83
  Peak 2: center 404.509 +/- 0.00887375, FWHM 5.45474 +/- 0.0297641, height 604.88, area 5182.78
```

It also writes the curves, the peak table and a summary of the run, and the figure, into the folder `results/raman`.

## If something does not work

| Symptom | Cause and remedy |
|---|---|
| **Run ROI Fit** is greyed out | No spectrum is loaded. Import the file first. |
| **Open ROI Deconvolution...** is greyed out | No region is selected. Set **Start:** and **End:** in the group **ROI**. |
| The numbers differ from the table | One of the settings differs. Compare the five settings in the table above. |
| The import fails or asks for columns that do not exist | The file has a different layout from the example. Use the first two columns. |