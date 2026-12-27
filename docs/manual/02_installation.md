# Installation

SpectraMap runs on Windows and Linux as a ready-to-run folder that needs no installation. On macOS, and on any other system with Python, you install it from the source code.

## Choose how to install

| System | How | Notes |
|---|---|---|
| Windows | Download the zip, unzip it and start `SpectraMap.exe`. | 64-bit. Developed and tested on Windows 11. It was not tested on Windows 10. |
| Linux | Download the tar.gz archive, extract it and start `SpectraMap`. | 64-bit. Built on Ubuntu 24.04: use that release or a newer distribution. One system library is needed. |
| macOS | Install from the source code with Python. | There is no ready-to-run download, and macOS is not covered by the automated tests. |
| Any system with Python | Install from the source code with `pip`. | Python 3.11 or later. |

The downloads are on the SpectraMap website and on the [releases page](https://github.com/Sherlock-191b/SpectraMap/releases) of the repository.



## Windows

1. Download `SpectraMap-windows-x64.zip`.
2. Unzip it with **Extract All…** in the file explorer, or with any other unzip tool.
3. Open the `SpectraMap` folder and double-click `SpectraMap.exe`. The start window opens.

> **Note.** Windows may show a SmartScreen warning the first time, because the program is not code-signed. Choose **More info**, then **Run anyway**.

Keep all the files of the `SpectraMap` folder together. You can move the whole folder, but not `SpectraMap.exe` alone.

To check the download, run `certutil -hashfile SpectraMap-windows-x64.zip SHA256` in PowerShell and compare the result with the text in `SpectraMap-windows-x64.zip.sha256`.

The command-line tool is in the same folder. Open PowerShell in the folder and run:

```powershell
.\spectramap-cli.exe --version
```

## Linux

1. Install the one system library that the Qt toolkit needs. On Debian and Ubuntu:

```bash
sudo apt install libxcb-cursor0
```

2. Extract the archive:

```bash
tar xzf SpectraMap-linux-x64.tar.gz
```

3. Start the program:

```bash
./SpectraMap/SpectraMap
```

Other distributions provide the same library under a different package name.

To check the download, run `sha256sum -c SpectraMap-linux-x64.tar.gz.sha256` in the folder that holds both files. The command-line tool is `./SpectraMap/spectramap-cli`.

## Installing from the source code

Use this on macOS, or on any system where you prefer to work with Python. You need Python 3.11 or later.

1. Get the code. With git:

```bash
git clone https://github.com/Sherlock-191b/SpectraMap.git
cd SpectraMap
```

Without git, download the repository as a zip file from GitHub, unzip it and open a terminal in the folder.

2. Create an environment and activate it. On Linux and macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

3. Install SpectraMap. The packages it needs (NumPy, SciPy, pandas, Matplotlib, PySide6, openpyxl and xlrd) are installed automatically.

```bash
pip install .
```

4. Start the graphical application, or the command-line tool:

```bash
spectramap
spectramap-cli --version
```

> **Note.** Every time you open a new terminal, activate the environment again before you start `spectramap`.

## Check the installation

- `spectramap-cli --version` prints `SpectraMap 1.0.0`.
- The graphical application opens a start window titled **SpectraMap**.
- `spectramap-cli validate --output-dir check --quick` runs a small version of the validation experiments in a few seconds and writes tables, figures and a report into the folder `check`.

## Example data

The archive `SpectraMap-examples.zip` holds the folder `examples`. It is also part of the source code.

| Folder | Content |
|---|---|
| `synthetic/raman_1d/` | Synthetic Raman spectra of SiO2/Si, hBN, MoS2 and combinations. Each spectrum has a `_truth.json` file with the true parameters. |
| `synthetic/pl_1d/` | Synthetic PL spectra of MoS2, WSe2 and hBN stacks, one of them on a wavelength axis. |
| `synthetic/raman_map_2d/mos2_on_sio2/` | A 16 × 12 Raman map of a MoS2 flake with per-pixel axis drift: a header file, an X-axis file and a Y-data file. |
| `experimental/` | Measured Raman and PL spectra and maps. Its `README.md` lists every file with its original name. |

The synthetic data can be regenerated at any time with `spectramap-cli synth examples`. The measured data is never changed by that command. The tutorials in this manual use `synthetic/raman_1d/mos2_on_sio2.csv` and the map in `synthetic/raman_map_2d/mos2_on_sio2/`.

## Updating and uninstalling

- **Downloaded folder:** to update, download the new version and unzip it next to the old one. To uninstall, delete the folder.
- **Source installation:** to update, get the new code and run `pip install .` again. To uninstall, run `pip uninstall spectramap`.

## Where SpectraMap keeps files

SpectraMap writes results only where you tell it to. It also keeps a log file named `spectramap.log` in the folder `.spectramap` of your user folder. If the program stops unexpectedly, this file helps to find the reason.

SpectraMap does not remember settings between sessions. Every window starts with its default values.