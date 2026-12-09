"""SpectraMap application entry point."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_DIRECTORY = PROJECT_ROOT / "src"

if str(SOURCE_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIRECTORY))

# Frozen (PyInstaller) builds unpack resources into sys._MEIPASS.
RESOURCE_ROOT = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT))

APPLICATION_NAME = "SpectraMap"
LOG_DIRECTORY = Path.home() / ".spectramap"
LOG_FILE = LOG_DIRECTORY / "spectramap.log"

# Windows taskbar icon fix: tells Windows this is a distinct desktop app.
if sys.platform == "win32":
    import ctypes

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "SpectraMap.App"
        )
    except Exception:
        pass

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from spectramap.gui.app_theme import apply_lab_dark_theme
from spectramap.gui.mode_selector_window import ModeSelectorWindow
from spectramap.gui.spin_cursor import install_spin_cursor_fix

_error_dialog_open = False


def configure_logging() -> None:
    """Send log messages to a rotating file in the user's home folder."""
    try:
        LOG_DIRECTORY.mkdir(parents=True, exist_ok=True)

        handler = RotatingFileHandler(
            LOG_FILE,
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s: %(message)s"
            )
        )

        root = logging.getLogger()
        root.setLevel(logging.INFO)
        root.addHandler(handler)

    except OSError:
        logging.basicConfig(level=logging.INFO)


def handle_uncaught_exception(exc_type, exc_value, exc_traceback) -> None:
    """Log unexpected errors and show one short message to the user."""
    global _error_dialog_open

    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    logging.getLogger("spectramap").error(
        "Unhandled exception",
        exc_info=(exc_type, exc_value, exc_traceback),
    )

    # Keep the traceback in the console while developing.
    sys.__excepthook__(exc_type, exc_value, exc_traceback)

    # Show only one dialog at a time, so a repeating error cannot flood the screen.
    if _error_dialog_open or QApplication.instance() is None:
        return

    _error_dialog_open = True

    try:
        QMessageBox(
            QMessageBox.Icon.Critical,
            "SpectraMap - Unexpected Error",
            f"Something went wrong:\n\n{exc_value}\n\n"
            f"Details were saved to:\n{LOG_FILE}",
        ).exec()
    finally:
        _error_dialog_open = False


def _debug_stray_widgets() -> None:
    """TEMPORARY: print widgets sitting at (0, 0) outside any layout."""
    for widget in QApplication.allWidgets():
        parent = widget.parentWidget()

        if parent is None or not widget.isVisible():
            continue

        in_layout = (
            parent.layout() is not None
            and parent.layout().indexOf(widget) >= 0
        )

        if in_layout or widget.pos().x() != 0 or widget.pos().y() != 0:
            continue

        text = widget.text() if hasattr(widget, "text") else ""

        print(
            type(widget).__name__,
            repr(text),
            widget.geometry(),
            "parent:",
            type(parent).__name__,
            "window:",
            widget.window().windowTitle(),
        )

def main() -> int:
    """Start the application at the workspace mode selector."""
    configure_logging()
    sys.excepthook = handle_uncaught_exception

    logging.getLogger("spectramap").info(
        "SpectraMap starting (Python %s)", sys.version.split()[0]
    )

    application = QApplication(sys.argv)
    application.setApplicationName(APPLICATION_NAME)
    application.setOrganizationName(APPLICATION_NAME)

    icon_path = RESOURCE_ROOT / "icon" / "app_icon.ico"

    if icon_path.exists():
        application.setWindowIcon(QIcon(str(icon_path)))

    try:
        apply_lab_dark_theme(application)
        install_spin_cursor_fix(application)

        selector = ModeSelectorWindow()
        selector.show()

        from PySide6.QtCore import QTimer

        QTimer.singleShot(20000, _debug_stray_widgets)

    except Exception as exc:
        logging.getLogger("spectramap").exception("Startup failed")

        QMessageBox.critical(
            None,
            "SpectraMap - Startup Failed",
            str(exc),
        )

        return 1

    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())