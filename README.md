# SpectraMap: 1D & 2D Spectral Analysis and Mapping Suite

![Platform](https://img.shields.io/badge/Platform-Windows%20x64-blue)
![Python Version](https://img.shields.io/badge/Python-3.10%2B-brightgreen)
![Framework](https://img.shields.io/badge/GUI-PySide6-orange)
![License](https://img.shields.io/badge/License-GPLv3-blue)
![Affiliation](https://img.shields.io/badge/Affiliation-IIT%20Kanpur-red)

<p align="center">
  <img src="icon/app_icon.png" alt="SpectraMap Logo" width="180" />
</p>

<p align="center">
  <strong>A physics-grounded, non-destructive scientific workbench for high-resolution 1D multi-peak spectral deconvolution and 2D hyperspectral spatial drift mapping.</strong>
</p>

---

## Table of Contents
- [Overview](#overview)
- [Visual Walkthrough & Features](#visual-walkthrough--features)
  - [1. Workspace Mode Selection](#1-workspace-mode-selection)
  - [2. 1D Spectral Workbench](#2-1d-spectral-workbench)
  - [3. 2D Hyperspectral Mapping & Spatial Diagnostics](#3-2d-hyperspectral-mapping--spatial-diagnostics)
- [Quick Start Guide for Lab Users (No Coding Required)](#quick-start-guide-for-lab-users-no-coding-required)
- [Developer & Contributor Guide (Run from Source)](#developer--contributor-guide-run-from-source)
- [Repository Architecture Topology](#repository-architecture-topology)
- [Golden Rules for Code Maintenance](#golden-rules-for-code-maintenance)
- [Author & Contact](#author--contact)

---

## Overview

**SpectraMap** bridges raw optical characterization (Raman, Photoluminescence, general optical/electronic transport) and quantitative physical modeling. Developed for experimental researchers, it eliminates black-box approximations and manual peak fitting through:

- **Non-Destructive Integrity:** Raw experimental intensity arrays are strictly preserved; background baselines and fit results are maintained in isolated analysis states with a full undo/redo history drawer.
- **Rigorous Background Subtraction:** Supports local boundary polynomial regression and penalized Asymmetric Least Squares (AsLS / Whittaker–Eilers) to follow fluorescence curvature without slicing through peak areas.
- **Objective Model Selection:** Automated lineshape fitting (Lorentzian, Gaussian, Pseudo-Voigt) penalized by the Bayesian Information Criterion ($\Delta\text{BIC}$) to prevent over-parameterization.
- **Sub-Pixel Spatial Drift Alignment:** Uses quadratic Taylor refinement on reference substrate phonons (e.g., Si $520.7\text{ cm}^{-1}$ or Rayleigh zero) to calibrate laser/grating drift per pixel without lossy data resampling.

---

## Visual Walkthrough & Features

### 1. Workspace Mode Selection
Launch `SpectraMap` to access the unified landing card selector, routing directly into either the single-spectrum 1D workbench or the 2D hyperspectral mapping engine.

<p align="center">
  <img src="docs/screenshots/01_mode_selector.png" alt="Workspace Mode Selector" width="750" />
</p>

---

### 2. 1D Spectral Workbench

#### A. Interactive Ingestion & Region of Interest (ROI)
Import standard `.txt`, `.csv`, or `.dat` multi-column spectral cuts. Drag visual ROI vertical boundaries on the live Matplotlib canvas with real-time coordinate synchronization.

<p align="center">
  <img src="docs/screenshots/02_1d_import_roi.png" alt="1D Import and ROI" width="750" />
</p>

#### B. Background Baseline Subtraction
Toggle between edge-anchored polynomials and Whittaker–Eilers Asymmetric Least Squares (AsLS) with real-time tuning of the smoothing parameter $\lambda$ and asymmetry penalty $p$.

<p align="center">
  <img src="docs/screenshots/03_1d_baseline_correction.png" alt="1D Baseline Correction" width="750" />
</p>

#### C. Satellite Multi-Peak Deconvolution Window
Open the dedicated deconvolution workbench to automatically detect peak centers using smoothed second-derivative negative minima and residual centroids. Inspect competing 1-to-5 peak models ranked by $\Delta\text{BIC}$, residual sum of squares ($RSS$), and reduced $\chi^2$.

<p align="center">
  <img src="docs/screenshots/04_1d_deconvolution_table.png" alt="1D Deconvolution Table" width="750" />
</p>

#### D. Tabular & Publication Export
Export high-resolution raster PNGs (up to 600 DPI) and publication-grade vector graphics (SVG, PDF). Export structured CSV tables embedding raw data, baseline, individual sub-peaks, total fit, pointwise residuals, and self-documenting `#` metadata headers.

<p align="center">
  <img src="docs/screenshots/05_1d_export_dialog.png" alt="1D Export Dialog" width="750" />
</p>

---

### 3. 2D Hyperspectral Mapping & Spatial Diagnostics

#### A. Multi-File Import & Dimension Verification
Load Header/Metadata files, X-dispersion vectors, and Y-intensity raster hypercubes. Inspect representative spectra (Mean, Median, Pointwise) alongside scan grid bounds.

<p align="center">
  <img src="docs/screenshots/06_2d_import_preview.png" alt="2D Import Preview" width="750" />
</p>

#### B. Sub-Pixel Reference Drift Calibration
Correct mechanical grating backlash and thermal sample drift by tracking a reference peak across every pixel. Parabolic 3-point Taylor refinement determines exact centroid shifts down to sub-pixel resolution.

<p align="center">
  <img src="docs/screenshots/07_2d_drift_calibration.png" alt="2D Drift Calibration" width="750" />
</p>

#### C. Batch High-Throughput Heatmap Generation
Execute an adaptive two-pass windowing fit across thousands of spatial raster points. Generate 2D spatial property tensors:
- **Peak Position:** Strain, doping, and localized phase variations.
- **FWHM / Linewidth:** Crystallinity, defect density, and mode lifetime.
- **Integrated Area / Amplitude:** Flake thickness and oscillator strength.
- **$R^2$ / Residual Quality:** Statistical convergence reliability.

<p align="center">
  <img src="docs/screenshots/08_2d_heatmap_generation.png" alt="2D Heatmap Generation" width="750" />
</p>

#### D. Interactive Diagnostics & Single-Pixel Inspector
Zoom into spatial sub-regions, adjust dynamic colormaps, apply SNR outlier masks, and double-click any spatial coordinate to summon the 3-panel **Single-Pixel Inspector** (Full ROI fit, zoomed $\pm 3\times\text{FWHM}$ lineshape, and pointwise residuals).

<p align="center">
  <img src="docs/screenshots/09_2d_pixel_window_diagnostics.png" alt="Single-Pixel Inspector Diagnostics" width="750" />
</p>

#### E. Heatmap Matrix & CSV Export
Export full spatial 2D matrices as CSV arrays alongside formatted figures with embedded physical scale bars and colorbars.

<p align="center">
  <img src="docs/screenshots/10_2d_heatmap_export.png" alt="2D Heatmap Export" width="750" />
</p>

---

## Quick Start Guide for Lab Users (No Coding Required)

No Python, Anaconda, or terminal commands are needed on the destination computer.

### Step 1: Download the Release
Download the packaged release archive:
`SpectraMap_v2.2_Windows_x64.zip`

### Step 2: Extract the Folder
> **Important:** Do **not** run the executable directly from inside the `.zip` archive.
1. Right-click `SpectraMap_v2.2_Windows_x64.zip` and select **Extract All...**.
2. Extract it to a permanent folder on your computer (e.g., `C:\Program Files\SpectraMap` or `C:\Users\<YourUsername>\Documents\SpectraMap`).

### Step 3: Create a Desktop Shortcut
1. Open the extracted folder.
2. Locate `SpectraMap.exe` (displaying the blue spectral lattice logo).
3. Right-click `SpectraMap.exe` $\to$ select **Show more options** (on Windows 11) $\to$ **Send to** $\to$ **Desktop (create shortcut)**.

<p align="center">
  <img src="docs/screenshots/11_desktop_shortcut_guide.png" alt="Desktop Shortcut Guide" width="600" />
</p>

### Step 4: First Launch Note
On the very first launch, Windows SmartScreen may show a prompt: *"Windows protected your PC — Unknown publisher"*.
- Click **More info**.
- Click **Run anyway**.
*(This occurs solely because in-house academic software does not use a commercial digital signing certificate).*

---

## Developer & Contributor Guide (Run from Source)

For developers extending lineshapes, adding baseline routines, or modifying the Qt interface:

### 1. Prerequisites
- 64-bit Python 3.10 or higher.
- Git.

### 2. Clone the Repository
```bash
git clone https://github.com/Sherlock-191b/SpectraMap_1D-2D-Plotting-app.git
cd SpectraMap_1D-2D-Plotting-app
```

### 3. Create a Virtual Environment & Install Dependencies
```bash
python -m venv venv
venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

*(Ensure `PySide6`, `numpy`, `scipy`, `matplotlib`, `pandas`, `openpyxl`, and `Pillow` are installed).*

### 4. Run the Application
```bash
python main.py
```

### 5. Build the Standalone Windows Executable
To bundle the repository into a distributable Windows application:
```bash
# 1. Generate multi-resolution icons (if modifying the icon)
python generate_icon.py

# 2. Compile via PyInstaller using the production spec file
pyinstaller SpectraMap.spec --clean
```
The output directory will be compiled at `dist/SpectraMap/` containing `SpectraMap.exe`.

---

## Repository Architecture Topology

The codebase uses a 6-layer decoupled design to prevent UI logic from interfering with mathematical state or numerical calculations:

```text
SpectraMap_1D-2D-Plotting-app/
├── src/raman_plotter/
│   ├── core/           # Immutable state models (OneDAnalysisState), undo/redo manager
│   ├── data/           # Parsers, coordinate integrity checks, monotonicity gates
│   ├── analysis/       # Non-linear regression, AsLS baselines, lineshapes, drift calibration
│   ├── visualization/  # Matplotlib styling, colormap normalizers, scalebars
│   ├── gui/            # PySide6 windows, dialogs, async worker threads (fit_worker.py)
│   └── export/         # Self-documenting CSV tables, metadata logging, image exporters
├── icon/
│   ├── generate_icon.py # Programmatic vector-to-raster icon generator
│   ├── app_icon.ico     # Windows application icon
│   └── app_icon.png     # Documentation logo
├── docs/screenshots/    # Documentation and manual walkthrough images
├── LICENSE              # GNU General Public License v3.0
├── AUTHORS.md           # Authorship and institutional attribution
├── CITATION.cff         # Automated GitHub & BibTeX citation metadata
├── requirements.txt     # Pinned Python dependencies
├── main.py              # Application entry point
└── SpectraMap.spec      # PyInstaller standalone freeze configuration
```

| Architectural Layer | Path | Core Responsibility |
| :--- | :--- | :--- |
| **Ingestion Tier** | `data/` | Parses multi-encoding files, validates strict array monotonicity, and checks 2D tensor dimensions. |
| **State Model Tier** | `core/` | Holds immutable session snapshots and linear undo/redo state stacks (`OneDHistoryManager`). |
| **Numerical Tier** | `analysis/` | Executes Levenberg–Marquardt optimization, AsLS minimization, multi-start seeding, and drift calibration. |
| **Graphics Tier** | `visualization/` | Handles canvas-agnostic rendering, dynamic aspect-ratio constraints, and colorbar layouts. |
| **Interface Tier** | `gui/` | Houses PySide6 windows, interactive splitters, live ROI cursors, and background threads (`QThread`). |
| **Export Tier** | `export/` | Generates `#` commented metadata tables, structured CSV logs, and vector figures. |

---

## Golden Rules for Code Maintenance

If you are modifying or extending this codebase:

1. **Understand Before Pasting:** If you use LLMs or external code snippets to implement features, make sure you understand every single line, array operation, and signal connection before committing it. If you cannot explain what a snippet does line-by-line, do not add it to the codebase.
2. **Validate Mathematical Outputs:** A running script does not mean the physics is correct. Always audit curve areas, baseline boundaries, and $\Delta\text{BIC}$ outputs against known ground-truth spectra before saving.
3. **Preserve Architectural Decoupling:** Never run heavy numerical curve fitting or baseline regressions directly inside GUI button handlers. All mathematical logic belongs in `analysis/`, background operations belong in `fit_worker.py`, and data persistence belongs in `core/`.
4. **Use Version Control:** Always branch and test changes locally with `python main.py` before rebuilding the `.exe` via PyInstaller.

---

## Author & Contact

**Sanju S. Pillai**  
Project Assistant  
Department of Physics, Indian Institute of Technology Kanpur (IIT Kanpur)  
Kanpur, Uttar Pradesh, India – 208016  

- **Email:** [sanju19111@gmail.com](mailto:sanju19111@gmail.com)  
- **Repository:** [https://github.com/Sherlock-191b/SpectraMap_1D-2D-Plotting-app.git](https://github.com/Sherlock-191b/SpectraMap_1D-2D-Plotting-app.git)