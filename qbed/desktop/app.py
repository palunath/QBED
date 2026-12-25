"""Native Qt entry point for the local QBED desktop application."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from qbed.desktop.main_window import MainWindow


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName("QBED Desktop")
    application.setOrganizationName("QBED")
    window = MainWindow()
    window.show()
    return application.exec()


__all__ = ["main"]
