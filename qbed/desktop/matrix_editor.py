"""Editable complex matrix table with spreadsheet-style copy and paste."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QTableWidget, QTableWidgetItem


MAX_MATRIX_DIMENSION = 128


def _format_complex(value: complex) -> str:
    real = float(value.real)
    imaginary = float(value.imag)
    if imaginary == 0.0:
        return f"{real:.10g}"
    if real == 0.0:
        return f"{imaginary:.10g}j"
    return f"{real:.10g}{imaginary:+.10g}j"


def _parse_complex(text: str, row: int, column: int) -> complex:
    normalized = text.strip().replace("i", "j").replace("I", "j")
    try:
        value = complex(normalized)
    except ValueError as error:
        raise ValueError(
            f"Invalid complex value at row {row + 1}, column {column + 1}: "
            f"{text!r}."
        ) from error
    if not math.isfinite(value.real) or not math.isfinite(value.imag):
        raise ValueError(
            f"Value at row {row + 1}, column {column + 1} must be finite."
        )
    return value


class MatrixTableWidget(QTableWidget):
    paste_error = Signal(str)
    matrix_edited = Signal()

    def __init__(self, rows: int = 2, columns: int = 2) -> None:
        super().__init__(rows, columns)
        self.setAlternatingRowColors(True)
        self.setSortingEnabled(False)
        self.horizontalHeader().setDefaultSectionSize(110)
        self.verticalHeader().setDefaultSectionSize(30)
        self.horizontalHeader().setStretchLastSection(True)
        self.verticalHeader().setDefaultSectionSize(30)
        self.set_matrix(np.eye(rows, columns, dtype=np.complex128))

    def set_matrix(self, matrix: np.ndarray, *, read_only: bool = False) -> None:
        values = np.asarray(matrix, dtype=np.complex128)
        if (
            values.ndim != 2
            or values.shape[0] < 1
            or values.shape[1] < 1
            or values.shape[0] > MAX_MATRIX_DIMENSION
            or values.shape[1] > MAX_MATRIX_DIMENSION
        ):
            raise ValueError(
                f"Matrix dimensions must be between 1 and {MAX_MATRIX_DIMENSION}."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Matrix values must be finite.")
        blocker = QSignalBlocker(self)
        self.clear()
        self.setRowCount(int(values.shape[0]))
        self.setColumnCount(int(values.shape[1]))
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                item = QTableWidgetItem(_format_complex(complex(values[row, column])))
                if read_only:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.setItem(row, column, item)
        del blocker

    def to_matrix(self) -> np.ndarray:
        rows, columns = self.rowCount(), self.columnCount()
        if not 1 <= rows <= MAX_MATRIX_DIMENSION:
            raise ValueError("The matrix must have between 1 and 128 rows.")
        if not 1 <= columns <= MAX_MATRIX_DIMENSION:
            raise ValueError("The matrix must have between 1 and 128 columns.")
        result = np.empty((rows, columns), dtype=np.complex128)
        for row in range(rows):
            for column in range(columns):
                item = self.item(row, column)
                if item is None or not item.text().strip():
                    raise ValueError(
                        f"Matrix cell ({row + 1}, {column + 1}) is empty."
                    )
                result[row, column] = _parse_complex(
                    item.text(), row, column
                )
        return result

    def add_row(self) -> None:
        if self.rowCount() >= MAX_MATRIX_DIMENSION:
            raise ValueError("The matrix row limit is 128.")
        row = self.rowCount()
        self.insertRow(row)
        for column in range(self.columnCount()):
            self.setItem(row, column, QTableWidgetItem("0"))

    def remove_row(self) -> None:
        if self.rowCount() <= 1:
            raise ValueError("A matrix must retain at least one row.")
        self.removeRow(self.currentRow() if self.currentRow() >= 0 else self.rowCount() - 1)

    def add_column(self) -> None:
        if self.columnCount() >= MAX_MATRIX_DIMENSION:
            raise ValueError("The matrix column limit is 128.")
        column = self.columnCount()
        self.insertColumn(column)
        for row in range(self.rowCount()):
            self.setItem(row, column, QTableWidgetItem("0"))

    def remove_column(self) -> None:
        if self.columnCount() <= 1:
            raise ValueError("A matrix must retain at least one column.")
        self.removeColumn(
            self.currentColumn()
            if self.currentColumn() >= 0
            else self.columnCount() - 1
        )

    def keyPressEvent(self, event) -> None:
        if event.matches(QKeySequence.StandardKey.Copy):
            self._copy_selection()
            return
        if event.matches(QKeySequence.StandardKey.Paste):
            try:
                self._paste_clipboard()
            except ValueError as error:
                self.paste_error.emit(str(error))
            return
        super().keyPressEvent(event)

    def _copy_selection(self) -> None:
        selected = self.selectedIndexes()
        if not selected:
            return
        top = min(index.row() for index in selected)
        bottom = max(index.row() for index in selected)
        left = min(index.column() for index in selected)
        right = max(index.column() for index in selected)
        lines = []
        for row in range(top, bottom + 1):
            values = []
            for column in range(left, right + 1):
                item = self.item(row, column)
                values.append(item.text() if item is not None else "")
            lines.append("\t".join(values))
        QApplication.clipboard().setText("\n".join(lines))

    def _paste_clipboard(self) -> None:
        text = QApplication.clipboard().text().strip()
        if not text:
            return
        rows = [line for line in text.splitlines() if line.strip()]
        separator = "\t" if any("\t" in line for line in rows) else ","
        values = [line.split(separator) for line in rows]
        if len(values) > MAX_MATRIX_DIMENSION or max(map(len, values)) > MAX_MATRIX_DIMENSION:
            raise ValueError("Pasted matrix dimensions are limited to 128 per side.")
        start_row = max(0, self.currentRow())
        start_column = max(0, self.currentColumn())
        new_rows = max(self.rowCount(), start_row + len(values))
        new_columns = max(self.columnCount(), start_column + max(map(len, values)))
        if new_rows > MAX_MATRIX_DIMENSION or new_columns > MAX_MATRIX_DIMENSION:
            raise ValueError("Pasted matrix dimensions are limited to 128 per side.")
        blocker = QSignalBlocker(self)
        self.setRowCount(new_rows)
        self.setColumnCount(new_columns)
        for row in range(new_rows):
            for column in range(new_columns):
                if self.item(row, column) is None:
                    self.setItem(row, column, QTableWidgetItem("0"))
        for row_offset, row_values in enumerate(values):
            for column_offset, text_value in enumerate(row_values):
                row = start_row + row_offset
                column = start_column + column_offset
                parsed = _parse_complex(text_value, row, column)
                self.setItem(
                    row,
                    column,
                    QTableWidgetItem(_format_complex(parsed)),
                )
        del blocker
        self.matrix_edited.emit()


__all__ = ["MAX_MATRIX_DIMENSION", "MatrixTableWidget"]
