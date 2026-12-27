# The 2D deconvolution window

The window **Deconvolution** is the second way to fit a map. Where the main workflow fits one target peak in every pixel, this window fits several overlapping components at once, and the result is one heat map for each component. You define the components, fit them to the representative spectrum, check the fit, and then fit every pixel. You open it with **Open deconvolution...** in group 9 of the [2D Map Plotter](08_2d_map_plotter.md#9-deconvolution-separate-workflow).

The window has its own models and baseline. It does not use the settings of group 8.

## The window

- **The plot** shows the representative spectrum and, after a fit, the components and their sum. It has the usual toolbar with **Zoom**, **Back**, **Fit**, **Inspect** and **Pick**.
- **The component table** is where you define the components.
- **The buttons and settings** below the table fit the spectrum and start the map.

![The deconvolution window of the 2D Map Plotter with two components and the fit of the representative spectrum, with the heat maps of the components](images/13_01_deconvolution_two_components.png)

*Figure 13.1. The deconvolution window of the 2D Map Plotter with two components and the fit of the representative spectrum, with the heat maps of the components.*

The control for the baseline is labelled **Baseline:** and sits below the table of components.

## The components

The table has one row for each component.

| Column | Meaning |
|---|---|
| **Name** | The name of the component, for example Peak 1. |
| **Model** | The line shape: Lorentzian, Gaussian or Pseudo-Voigt. |
| **Center** | The starting position. |
| **FWHM** | The starting full width at half maximum. |
| **Amplitude** | The starting height. |
| **Fix C**, **Fix W**, **Fix A** | Hold the centre, the width or the amplitude at the starting value. |
| **Min C**, **Max C** | The lowest and the highest allowed centre. |
| **Min W**, **Max W** | The lowest and the highest allowed width. |
| **Min A**, **Max A** | The lowest and the highest allowed amplitude. |
| **Mixing** | The Lorentzian fraction, from 0 to 1. It is used by Pseudo-Voigt components only. |
| **Fix M** | Holds the mixing at its starting value. |
| **Min M**, **Max M** | The lowest and the highest allowed mixing. |

An empty limit means that the value is not limited. Fixed and limited values are the way to tell the fit what you know about the sample, for example the position of a line that does not shift.

| Control | Effect |
|---|---|
| **Add component** | Adds a row. |
| **Remove selected** | Removes the selected rows. |
| **Pick Centers on Preview** | Click the plot to set the centre of the selected row. The selection then moves to the next row. |

Set the starting values of every new row: **Center**, **FWHM** and **Amplitude**.

A new row is named Peak and its number, and it uses the model Lorentzian. Its centre starts in the middle of the ROI (of the whole spectrum when there is no ROI). Its FWHM starts at one twentieth of the width of that range, and its amplitude at the spread of the spectrum there, the highest value minus the lowest. The limits start as follows: the centre between the two ends of the range, the FWHM from twice the point spacing to the whole range, the amplitude from 0 to ten times the spread, and the mixing from 0 to 1.

## Fit the representative spectrum

| Control | Effect | Default | Choices |
|---|---|---|---|
| Baseline | A local baseline that is fitted together with the components. | Constant | Constant, Linear, Polynomial degree 2 |
| **Fit representative spectrum** | Fits the components to the representative spectrum. | | |

After the fit, the status line shows the R² of the fit, and a summary lists the fitted value of every component with its uncertainty of one standard deviation. Before the fit, the summary reads "Fitted component values appear here after a representative fit."

Check this fit before you go on. If the components are wrong here, the map will be wrong in every pixel. If the fit fails, a dialog **Deconvolution** says why.

## Fit the map

| Control | Effect | Default |
|---|---|---|
| **Quick validation — first 25 rows** | Fits only the first 25 spatial rows of the map, to check the settings before the full run. | Off |
| **Generate heat map** | Fits every pixel and opens the heat-map editor. | |
| Labeling rule | How components of the same model are labelled Peak 1, Peak 2, ... in every pixel. | Closest to representative fit |

**Generate heat map** first fits the representative spectrum again. If that fails, the dialog "The representative fit failed, so the map was not started." appears. While the map is fitted, a progress window **Deconvolution** with the text "Fitting deconvolution grid..." shows the percentage and has a **Cancel** button. Both buttons are switched off during the run.

The labeling rule has two choices, **Closest to representative fit** and **Left to right**. Components of the same model with nothing fixed are interchangeable, so a rule is needed. You can change it later in the [heat-map editor](09_heatmap_editor.md#component-labeling).

### Quick validation

A quick validation shows its result at once, but the result is partial. A label reads, for example, "Partial result: rows 1–25 of 60 were fitted. Run the complete map before exporting." If a complete heat map is already open, SpectraMap asks "A complete heatmap is already open. This quick-validation run contains only the first 25 rows. Replace the complete heatmap?" under the title **Partial deconvolution result**.

> **Warning.** Do not export from a partial result. The maps contain only the rows that were fitted.

## Messages

| Message | Meaning |
|---|---|
| Fitted component values appear here after a representative fit. | No representative fit has been run yet. |
| Fitting deconvolution grid... | The map is being fitted. |
| Partial result: only the first 25 rows were fitted. Run the complete map before exporting. | A quick validation is shown. |
| The representative fit failed, so the map was not started. | The components do not fit the representative spectrum. |