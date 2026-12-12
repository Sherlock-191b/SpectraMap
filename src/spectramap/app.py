# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Sanju S Pillai and Sudipta Dubey

"""SpectraMap application start-up: logging, error handling and the Qt event loop."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from spectramap.gui.app_theme import apply_lab_dark_theme
from spectramap.gui.mode_selector_window import ModeSelectorWindow
from spectramap.gui.spin_cursor import install_spin_cursor_fix

APPLICATION_NAME = "SpectraMap"
APP_USER_MODEL_ID = "SpectraMap.App"
ICON_PATH = Path(__file__).resolve().parent / "resources" / "app_icon.ico"
LOG_DIRECTORY = Path.home() / ".spectramap"
LOG_FILE = LOG_DIRECTORY / "spectramap.log"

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


def set_windows_app_id(platform: str = sys.platform) -> None:
    """Tell Windows this is a distinct desktop app, so the taskbar shows our icon."""
    if platform != "win32":
        return

    import ctypes

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            APP_USER_MODEL_ID
        )
    except Exception:
        pass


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


def main(argv: list[str] | None = None) -> int:
    """Start the application at the workspace mode selector."""
    configure_logging()
    sys.excepthook = handle_uncaught_exception
    set_windows_app_id()

    logging.getLogger("spectramap").info(
        "SpectraMap starting (Python %s)", sys.version.split()[0]
    )

    application = QApplication(sys.argv if argv is None else list(argv))
    application.setApplicationName(APPLICATION_NAME)
    application.setOrganizationName(APPLICATION_NAME)

    if ICON_PATH.exists():
        application.setWindowIcon(QIcon(str(ICON_PATH)))

    try:
        apply_lab_dark_theme(application)
        install_spin_cursor_fix(application)

        selector = ModeSelectorWindow()
        selector.show()

    except Exception as exc:
        logging.getLogger("spectramap").exception("Startup failed")

        QMessageBox.critical(
            None,
            "SpectraMap - Startup Failed",
            str(exc),
        )

        return 1

    return application.exec()
