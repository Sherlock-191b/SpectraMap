from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent

SOURCE_DIRECTORY = PROJECT_ROOT / "src"

if str(SOURCE_DIRECTORY) not in sys.path:
  sys.path.insert(
      0,
      str(SOURCE_DIRECTORY),
  )

# Windows taskbar icon fix: tells Windows this is a distinct desktop app
if sys.platform == "win32":
  import ctypes

  try:
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
        "ScientificSuite.SpectraMap.App.1.0"
    )
  except Exception:
    pass

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
)

from raman_plotter.gui.app_theme import (
    apply_lab_dark_theme,
)

from raman_plotter.gui.mode_selector_window import (
    ModeSelectorWindow,
)


def main() -> int:
  """Start the application at the workspace mode selector."""
  application = QApplication(sys.argv)

  application.setApplicationName("Spectral Plotter and Map Analyzer")

  # Resolve icon path right next to main.py
  icon_path = PROJECT_ROOT / "app_icon.ico"
  if icon_path.exists():
    app_icon = QIcon(str(icon_path))
    application.setWindowIcon(app_icon)

  try:
    apply_lab_dark_theme(application)

    selector = ModeSelectorWindow()

    # Apply icon directly to the window if available
    if icon_path.exists():
      selector.setWindowIcon(QIcon(str(icon_path)))

    selector.show()

  except Exception as exc:
    from PySide6.QtWidgets import QMessageBox

    QMessageBox.critical(
        None,
        "Application Startup Failed",
        str(exc),
    )

    return 1

  return application.exec()


if __name__ == "__main__":
  raise SystemExit(main())