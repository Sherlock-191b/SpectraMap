# Tutorial: your first map

In this tutorial you import a synthetic Raman map, calibrate every pixel against the silicon line, fit the MoS2 A1g line in every pixel and look at the heat maps. It takes about fifteen minutes.

## Before you start

- SpectraMap is installed (see [Installation](02_installation.md#installation)).
- You have the folder `examples/synthetic/raman_map_2d/mos2_on_sio2/`. It holds the three files of a map: a header file, an X-axis file and a Y-data file. The map has 16 × 12 pixels with 521 spectral points each, covers 16 µm × 12 µm and shows a MoS2 flake on silicon. The axis of every pixel is shifted by a different amount, as happens when the spectrometer drifts.
- The line that you fit is the A1g line near 404.5 cm⁻¹. Its neighbour, the E2g line, lies at lower wavenumbers.

## Open the 2D workspace

1. Start SpectraMap. On the card **2D Map Plotter**, click **Open 2D Plotter**. The window **SpectraMap: 2D Map Plotter** opens.
2. The left column is a workflow with nine numbered groups, from **1. Import** to **9. Deconvolution (separate workflow)**. Work through them from top to bottom. On the right are the preview of the representative spectrum and, below it, the **Representative grid**.

![The empty 2D Map Plotter](images/04_01_2d_plotter_empty.png)

*Figure 4.1. The empty 2D Map Plotter.*


## Import the map

1. In the group **1. Import**, click **Auto-detect from folder**.
2. In the dialog **Select data folder**, choose the folder `mos2_on_sio2`. SpectraMap looks at the content of the files, finds the header, the X-axis file and the Y-data file, and loads them. A progress window **Auto Upload** is shown meanwhile.
3. In the group **2. Dataset validation**, check that all three files are accepted. **Header information** shows the size of the map (16 × 12), the 521 spectral points and the scan unit.

If the folder holds other files, or you want to choose the files yourself, click **Import files manually** instead and choose the header, X-axis and Y-data files with the three **Choose...** buttons.

![The groups Import and Dataset validation after loading the map](images/04_02_2d_import_validation.png)

*Figure 4.2. The groups 1. Import and 2. Dataset validation after loading the map. The red box marks the validation messages and the header information.*



## Look at the representative spectrum

In the group **3. Representative spectrum**, **Source:** is **Median spectrum**. The preview shows the median over all pixels. The other choices are **Mean spectrum** and **Selected pixel**. To look at a single pixel, click it in the **Representative grid**; the source changes to **Selected pixel** by itself.

## Select the region of interest

In the group **4. ROI selection**, type `390` in **Start:** and `420` in **End:**, and press Enter. The region is shaded in the preview. Before you enter values, the fields hold 10% and 90% of the spectral range, and no region is active. **Clear ROI** removes the region.

## Choose the target peak

1. In the group **5. Peak detection**, click **Detect peaks**. The sliders **Prominence**, **Distance** and **Width** set how strict the detection is; the defaults are a good start. The detected peaks appear in a table with the columns **Keep**, **Peak**, **Position**, **Intensity** and **Remove**.
2. In the group **6. Target peak**, choose the peak near 404.5 in **Selected target:**.

This step is optional. If you choose no target, **Generate heat map** uses the strongest prominent peak in the region, which here is the same peak. **Add peak manually** lets you click a position in the preview, and **Clear peaks** removes all detected peaks.

## Calibrate the axis

1. In the group **7. Calibration**, choose **Known reference within a range** in **Method:**. The other methods are **None / Raw relative axis**, which is the default, and **Rayleigh zero-reference**.
2. Enter `505` in **Reference xmin:**, `535` in **Reference xmax:** and `520.7` in **Known reference position:**. The silicon line lies between 505 and 535 cm⁻¹ and its known position is 520.7 cm⁻¹.
3. Click **Apply calibration**. SpectraMap fits the silicon line in every pixel and shifts the axis of each pixel so that the line sits at 520.7 cm⁻¹. The label under the preview changes from **Axis: raw** to **Axis: calibrated**.

All 192 pixels can be calibrated. The shifts have a mean of −0.011 cm⁻¹ and a standard deviation of 0.53 cm⁻¹; the smallest is −1.131 cm⁻¹ and the largest 1.236 cm⁻¹. **Clear calibration** returns to the raw axis.

![The group Calibration with the values entered](images/04_03_2d_calibration_values.png)

*Figure 4.3. The group 7. Calibration with the values entered.*

## Fit and draw the heat map

1. In the group **8. Peak model, baseline and heat map**, keep **Model:** at Lorentzian and **Baseline:** at Constant.
2. Click **Generate heat map**. A progress window shows the fit; you can cancel it.
3. The heat-map editor opens with the map of the peak position. Pixels with a valid fit are coloured; pixels without a peak, outside the flake, are light grey.

![The heat map of the peak position in the heat-map editor](images/04_04_heatmap_peak_position.png)

*Figure 4.4. The heat map of the peak position in the heat-map editor.*

## Explore the result

- Change **Quantity:** to FWHM, peak amplitude, peak area, fit residual or R² to draw the other maps.
- Double-click a pixel to open its spectrum and fit in the window **Selected pixel spectrum**.
- The panel for quality filters hides pixels without changing the fit: the detection confidence, the minimum R² and **Show only valid pixels**.
- **Save image...** writes the map as an image. **Export complete data CSV...** writes the fitted parameters of every pixel.

Every control is described in [The heat-map editor](09_heatmap_editor.md#the-heat-map-editor) and in [The Selected pixel spectrum window](10_pixel_window.md#the-selected-pixel-spectrum-window).

## What to expect

A run of the same map on the command line, with the fit window narrowed to 1.5 times the FWHM on each side of the peak (`local_window_multiplier=1.5`), gives these values. They are the reference for this tutorial.

| Quantity | Mean | Standard deviation | Range |
|---|---|---|---|
| Peak position (cm⁻¹) | 404.479 | 0.359 | 403.828 to 405.109 |
| FWHM (cm⁻¹) | 5.459 | 0.140 | 5.130 to 5.726 |
| R² | 0.99931 | 0.00013 | 0.99887 to 0.99960 |

Of the 192 pixels, 124 have a valid fit, 66 have no peak and 2 fits fail. The true position is 404.5 cm⁻¹ and the true width 5.5 cm⁻¹.

> **Note.** By default the fit window of each pixel is three times the FWHM on each side of the peak. Next to the E2g line, this window includes part of the E2g tail, which the single-peak model does not describe, and the fitted FWHM comes out about 4% below the true value. A narrower window keeps the neighbouring line out. The position is not affected.

The group Quality filters of the heat-map editor gives the numbers of the map that is shown. With the raw axis, without a calibration, its summary line reads, for example, "Shown 124 of 192 pixels. No peak: 67. Failed: 1. Hidden by R²: 0. Hidden by confidence: 0. Masked: 0."

## Check the result on the command line

```powershell
spectramap-cli map2d examples/synthetic/raman_map_2d/mos2_on_sio2 --roi 390 420 --reference-position 520.7 --reference-range 505 535 --peak 404.5 --quantity peak_position --quantity fwhm --fit-setting local_window_multiplier=1.5 --output-dir results/map --figure-format png
```

The report that it prints is:

```text
Map: 16 x 12 pixels, 521 spectral points (1/cm)
Calibration: 192 of 192 pixels valid, offset -0.0114429 +/- 0.533492 (min -1.13059, max 1.23598)
Model: Lorentzian, region 390 to 420
Peak 1: 124 valid pixels (fit_failed 2, no_peak 66, valid 124)
  peak_position: 404.479 +/- 0.358762 (min 403.828, max 405.109)
  fwhm: 5.45887 +/- 0.139504 (min 5.13035, max 5.72616)
  r_squared: 0.999308 +/- 0.00013461 (min 0.998871, max 0.999603)
  fit window: 396.293 to 412.666
  pixels at or below q = 0.01: 124
```

It writes the fitted parameters of every pixel (a CSV file), a summary (a JSON file) and the two heat maps into the folder `results/map`.

## If something does not work

| Symptom | Cause and remedy |
|---|---|
| **Generate heat map** is greyed out | The files are not loaded and validated yet. Check the group **2. Dataset validation**. |
| **Apply calibration** is greyed out | No method with a reference is chosen, or no data is loaded. Choose **Known reference within a range**. |
| Many pixels are grey after the fit | They have no statistically supported peak. Check the region and the target peak, or review the flagged pixels in the heat-map editor. |
| The silicon line is not found | The reference range does not contain the line. Use the inspection tools of the preview to read its position. |