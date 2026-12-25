"""Local experiment history with open, rename, duplicate, delete, and export."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qbed.desktop.storage import DesktopExperimentStore


class HistoryPage(QWidget):
    experiment_opened = Signal(object)

    def __init__(self, store: DesktopExperimentStore) -> None:
        super().__init__()
        self.store = store
        root = QVBoxLayout(self)
        title = QLabel("Experiment History")
        title.setObjectName("pageTitle")
        root.addWidget(title)
        self.location = QLabel(f"Local storage: {store.root}")
        self.location.setWordWrap(True)
        root.addWidget(self.location)
        actions = QHBoxLayout()
        self.open_button = QPushButton("Open")
        self.open_button.clicked.connect(self._open)
        self.rename_button = QPushButton("Rename")
        self.rename_button.clicked.connect(self._rename)
        self.duplicate_button = QPushButton("Duplicate")
        self.duplicate_button.clicked.connect(self._duplicate)
        self.delete_button = QPushButton("Delete")
        self.delete_button.clicked.connect(self._delete)
        self.export_button = QPushButton("Export ZIP")
        self.export_button.clicked.connect(self._export_zip)
        self.html_button = QPushButton("Export HTML report")
        self.html_button.clicked.connect(self._export_html)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        for button in (
            self.open_button,
            self.rename_button,
            self.duplicate_button,
            self.delete_button,
            self.export_button,
            self.html_button,
            self.refresh_button,
        ):
            actions.addWidget(button)
        root.addLayout(actions)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Name", "Created", "Method", "Shape", "Status"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        root.addWidget(self.table, 1)
        self.status = QLabel("Experiments are stored on this computer only.")
        root.addWidget(self.status)
        self.table.doubleClicked.connect(self._open)
        self.refresh()

    def refresh(self) -> None:
        try:
            records = self.store.list_experiments()
        except (OSError, ValueError, TypeError) as error:
            self.status.setText(f"Unable to read experiment history: {error}")
            return
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            identifier = str(record["experiment_id"])
            fields = (
                str(record.get("name", "")),
                str(record.get("created_at", "")),
                str(record.get("method_id", "")),
                str(record.get("matrix_shape", "")),
                str(record.get("status", "")),
            )
            for column, text in enumerate(fields):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, identifier)
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()
        self.status.setText(f"{len(records)} saved local experiments.")

    def _selected_id(self) -> str | None:
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def _open(self, *_args) -> None:
        identifier = self._selected_id()
        if identifier is None:
            QMessageBox.information(self, "Open experiment", "Select an experiment.")
            return
        try:
            payload = self.store.load(identifier)
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, "Open experiment", str(error))
            return
        self.experiment_opened.emit(payload)

    def _rename(self) -> None:
        identifier = self._selected_id()
        if identifier is None:
            QMessageBox.information(self, "Rename", "Select an experiment.")
            return
        old_name = str(self.table.item(self.table.currentRow(), 0).text())
        name, accepted = QInputDialog.getText(
            self, "Rename experiment", "Name:", text=old_name
        )
        if not accepted:
            return
        try:
            self.store.rename(identifier, name)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Rename experiment", str(error))
            return
        self.refresh()

    def _duplicate(self) -> None:
        identifier = self._selected_id()
        if identifier is None:
            QMessageBox.information(self, "Duplicate", "Select an experiment.")
            return
        try:
            self.store.duplicate(identifier)
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, "Duplicate experiment", str(error))
            return
        self.refresh()

    def _delete(self) -> None:
        identifier = self._selected_id()
        if identifier is None:
            QMessageBox.information(self, "Delete", "Select an experiment.")
            return
        confirm = QMessageBox.question(
            self,
            "Delete experiment",
            "Delete this local experiment and its files?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.delete(identifier)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Delete experiment", str(error))
            return
        self.refresh()

    def _export_zip(self) -> None:
        identifier = self._selected_id()
        if identifier is None:
            QMessageBox.information(self, "Export", "Select an experiment.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export experiment bundle", f"qbed-{identifier}.zip", "ZIP (*.zip)"
        )
        if not filename:
            return
        try:
            with open(filename, "wb") as stream:
                stream.write(self.store.export_bytes(identifier))
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Export experiment", str(error))

    def _export_html(self) -> None:
        identifier = self._selected_id()
        if identifier is None:
            QMessageBox.information(self, "Export", "Select an experiment.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export local HTML report",
            f"qbed-{identifier}.html",
            "HTML files (*.html)",
        )
        if not filename:
            return
        try:
            report = self.store.export_html(identifier)
            with open(filename, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(report)
        except (OSError, ValueError, TypeError) as error:
            QMessageBox.warning(self, "Export HTML", str(error))


__all__ = ["HistoryPage"]
