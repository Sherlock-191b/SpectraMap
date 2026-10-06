import sys
from pathlib import Path

PROJECT_ROOT = Path(
    __file__
).resolve().parent

SOURCE_DIRECTORY = PROJECT_ROOT / "src"

if str(
    SOURCE_DIRECTORY
) not in sys.path:
    sys.path.insert(
        0,
        str(
            SOURCE_DIRECTORY
        ),
    )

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
    application = QApplication(
        sys.argv
    )

    application.setApplicationName(
        "Spectral Plotter and Map Analyzer"
    )

    try:
        apply_lab_dark_theme(
            application
        )

        selector = ModeSelectorWindow()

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
    raise SystemExit(
        main()
    )