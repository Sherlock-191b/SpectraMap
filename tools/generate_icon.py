# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""Generate the application icon (PNG and ICO) in src/spectramap/resources.

Run from the project root after installing the extra that provides Pillow:

    pip install -e ".[tools]"
    python tools/generate_icon.py
"""

from pathlib import Path
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "src" / "spectramap" / "resources"


def build_icon():
  png_output = OUTPUT_DIR / "app_icon.png"
  ico_output = OUTPUT_DIR / "app_icon.ico"

  fig = plt.figure(figsize=(8, 8), dpi=128)
  ax = fig.add_axes([0, 0, 1, 1])
  ax.set_xlim(0, 100)
  ax.set_ylim(0, 100)
  ax.axis("off")

  # 1. Base Squircle / Rounded Frame (Slate Dark Palette)
  bg_outer = patches.FancyBboxPatch(
      (4, 4),
      92,
      92,
      boxstyle="round,pad=0,rounding_size=20",
      facecolor="#181B20",
      edgecolor="#343B48",
      linewidth=5,
  )
  ax.add_patch(bg_outer)

  bg_inner = patches.FancyBboxPatch(
      (7, 7),
      86,
      86,
      boxstyle="round,pad=0,rounding_size=18",
      facecolor="#20242B",
      edgecolor="#282D37",
      linewidth=2,
  )
  ax.add_patch(bg_inner)

  # 2. Upper Tier: 2D Spatial Heatmap Grid
  grid_rows, grid_cols = 5, 5
  gx_origin, gy_origin = 20, 52
  cell_w, cell_h = 11.5, 6.5
  shear_x = 3.2

  z_values = np.array([
      [0.1, 0.2, 0.4, 0.3, 0.1],
      [0.2, 0.5, 0.8, 0.6, 0.2],
      [0.3, 0.8, 1.0, 0.9, 0.4],
      [0.2, 0.6, 0.8, 0.5, 0.2],
      [0.1, 0.2, 0.3, 0.2, 0.1],
  ])

  cmap = plt.get_cmap("viridis")
  for r in range(grid_rows):
    for c in range(grid_cols):
      x = gx_origin + c * cell_w + r * shear_x
      y = gy_origin + r * cell_h
      color = cmap(z_values[r, c])
      poly = patches.Polygon(
          [
              [x, y],
              [x + cell_w - 0.8, y],
              [x + cell_w - 0.8 + shear_x, y + cell_h - 0.6],
              [x + shear_x, y + cell_h - 0.6],
          ],
          facecolor=color,
          edgecolor="#181B20",
          linewidth=1.2,
          alpha=0.88,
      )
      ax.add_patch(poly)

  # 3. Lower Tier: 1D Spectral Deconvolved Doublet Curve
  x = np.linspace(12, 88, 500)
  p1 = 30.0 * (2.5**2) / ((x - 42.0) ** 2 + 2.5**2)
  p2 = 42.0 * (3.2**2) / ((x - 58.0) ** 2 + 3.2**2)
  baseline = 16.0 + 0.05 * (x - 50)
  total_curve = baseline + p1 + p2

  ax.fill_between(
      x, baseline, baseline + p1, color="#2E86C1", alpha=0.35, linewidth=0
  )
  ax.fill_between(
      x, baseline, baseline + p2, color="#3B82F6", alpha=0.45, linewidth=0
  )
  ax.plot(
      x,
      baseline,
      color="#E67E22",
      linestyle="--",
      linewidth=2.2,
      label="Baseline",
  )
  ax.plot(x, total_curve, color="#93C5FD", linewidth=5.5, alpha=0.3)
  ax.plot(x, total_curve, color="#60A5FA", linewidth=3.2, zorder=10)

  ax.plot(
      42.0,
      baseline[np.argmin(np.abs(x - 42.0))] + 30.0,
      marker="o",
      markersize=6,
      color="#FFFFFF",
      markeredgecolor="#2E86C1",
      markeredgewidth=2,
      zorder=12,
  )
  ax.plot(
      58.0,
      baseline[np.argmin(np.abs(x - 58.0))] + 42.0,
      marker="o",
      markersize=7,
      color="#FFFFFF",
      markeredgecolor="#60A5FA",
      markeredgewidth=2,
      zorder=12,
  )

  # Save master PNG
  plt.savefig(
      png_output,
      format="png",
      dpi=128,
      facecolor="none",
      edgecolor="none",
      bbox_inches="tight",
      pad_inches=0,
  )
  plt.close(fig)

  # Convert into multi-size Windows .ico bundle
  img = Image.open(png_output)
  icon_sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)]
  img.save(ico_output, format="ICO", sizes=icon_sizes)

  print(f"[DONE] Saved PNG: {png_output}")
  print(f"[DONE] Saved ICO: {ico_output}")


if __name__ == "__main__":
  build_icon()