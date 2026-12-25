"""Native Matrix Lab page for complex matrix input and operations."""

from __future__ import annotations

from pathlib import Path
from pprint import pformat

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from qbed.desktop.matrix_editor import MatrixTableWidget
from qbed.desktop.matrix_operations import (
    MatrixOperationResult,
    execute_operation,
    generate_matrix,
    inspect_matrix,
)
from qbed.desktop.qt_support import Worker
from qbed.web.matrix_input import load_matrix_upload, parse_matrix_text


_OPERATIONS = (
    ("Addition A + B", "add"),
    ("Subtraction A - B", "subtract"),
    ("Multiplication A B", "multiply"),
    ("Scalar multiplication", "scale"),
    ("Kronecker product A ⊗ B", "kronecker"),
    ("Transpose Aᵀ", "transpose"),
    ("Adjoint A†", "adjoint"),
    ("Inverse A⁻¹", "inverse"),
    ("Integer power A^k", "power"),
    ("Commutator [A,B]", "commutator"),
    ("Anticommutator {A,B}", "anticommutator"),
    ("SVD", "svd"),
    ("QR decomposition", "qr"),
    ("Eigen-decomposition", "diagonalize"),
    ("Polar decomposition", "polar"),
    ("Hermitian spectral decomposition", "spectral"),
)


class MatrixLabPage(QWidget):
    matrix_changed = Signal(object, str)
    operation_completed = Signal(object, str, object, object)

    def __init__(self) -> None:
        super().__init__()
        self._result: MatrixOperationResult | None = None
        self._worker: Worker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        title = QLabel("Matrix Lab")
        title.setObjectName("pageTitle")
        root.addWidget(title)
        root.addWidget(
            QLabel(
                "Edit complex matrices, run an explicit operation, inspect numerical "
                "properties, then pass the selected result to the encoding lab."
            )
        )

        controls = QHBoxLayout()
        self.generator = QComboBox()
        for label, value in (
            ("Random complex", "random"),
            ("Identity", "identity"),
            ("Zero", "zero"),
            ("Diagonal", "diagonal"),
            ("Hermitian", "hermitian"),
            ("Unitary", "unitary"),
            ("Circulant", "circulant"),
            ("Sparse", "sparse"),
        ):
            self.generator.addItem(label, value)
        self.dimension = QSpinBox()
        self.dimension.setRange(1, 128)
        self.dimension.setValue(4)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2_147_483_647)
        self.generate_button = QPushButton("Generate in A")
        self.generate_button.clicked.connect(self._generate)
        self.import_button = QPushButton("Import into active matrix")
        self.import_button.clicked.connect(self._import_matrix)
        self.export_button = QPushButton("Export selected matrix")
        self.export_button.clicked.connect(self._export_matrix)
        for widget in (
            QLabel("Example"),
            self.generator,
            QLabel("N"),
            self.dimension,
            QLabel("Seed"),
            self.seed,
            self.generate_button,
            self.import_button,
            self.export_button,
        ):
            controls.addWidget(widget)
        controls.addStretch(1)
        root.addLayout(controls)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        self.input_tabs = QTabWidget()
        self.matrix_a = MatrixTableWidget(2, 2)
        self.matrix_b = MatrixTableWidget(2, 2)
        self.matrix_a.set_matrix(np.eye(2, dtype=np.complex128))
        self.matrix_b.set_matrix(np.eye(2, dtype=np.complex128))
        self.matrix_a.paste_error.connect(self._show_error)
        self.matrix_b.paste_error.connect(self._show_error)
        self.matrix_a.matrix_edited.connect(self._input_a_changed)
        self.input_tabs.addTab(self._table_panel(self.matrix_a), "Matrix A")
        self.input_tabs.addTab(self._table_panel(self.matrix_b), "Matrix B")
        self.input_tabs.currentChanged.connect(self._update_active_matrix)
        self.matrix_a.cellChanged.connect(self._input_a_changed)
        left_layout.addWidget(self.input_tabs)

        operation_form = QFormLayout()
        self.operation = QComboBox()
        for label, value in _OPERATIONS:
            self.operation.addItem(label, value)
        self.operation.currentIndexChanged.connect(self._update_operation_controls)
        self.scalar = QLineEdit("1")
        self.power = QSpinBox()
        self.power.setRange(-128, 128)
        self.power.setValue(2)
        operation_form.addRow("Operation", self.operation)
        operation_form.addRow("Scalar", self.scalar)
        operation_form.addRow("Integer exponent", self.power)
        left_layout.addLayout(operation_form)
        operation_actions = QHBoxLayout()
        self.apply_button = QPushButton("Apply operation")
        self.apply_button.setObjectName("primaryButton")
        self.apply_button.clicked.connect(self._run_operation)
        self.use_result_button = QPushButton("Use result as A")
        self.use_result_button.clicked.connect(self._use_result_as_a)
        operation_actions.addWidget(self.apply_button)
        operation_actions.addWidget(self.use_result_button)
        left_layout.addLayout(operation_actions)
        self.status = QLabel("Ready.")
        self.status.setWordWrap(True)
        left_layout.addWidget(self.status)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.addWidget(QLabel("Operation result"))
        self.result_table = MatrixTableWidget(2, 2)
        self.result_table.set_matrix(np.eye(2), read_only=True)
        right_layout.addWidget(self.result_table, 3)
        right_layout.addWidget(QLabel("Properties and diagnostics"))
        self.properties = QPlainTextEdit()
        self.properties.setReadOnly(True)
        right_layout.addWidget(self.properties, 2)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([620, 620])
        root.addWidget(splitter, 1)
        self._update_operation_controls()
        self._update_active_matrix()

    def _table_panel(self, table: MatrixTableWidget) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        dimension_actions = QHBoxLayout()
        for label, action in (
            ("+ Row", table.add_row),
            ("− Row", table.remove_row),
            ("+ Column", table.add_column),
            ("− Column", table.remove_column),
        ):
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, fn=action: self._resize_table(fn))
            dimension_actions.addWidget(button)
        dimension_actions.addStretch(1)
        layout.addLayout(dimension_actions)
        layout.addWidget(table)
        return panel

    def _resize_table(self, action) -> None:
        try:
            action()
            self._input_a_changed() if self.input_tabs.currentIndex() == 0 else None
        except ValueError as error:
            self._show_error(str(error))

    def _update_operation_controls(self) -> None:
        operation = self.operation.currentData()
        self.scalar.setEnabled(operation == "scale")
        self.power.setEnabled(operation == "power")

    def _active_table(self) -> MatrixTableWidget:
        return self.matrix_a if self.input_tabs.currentIndex() == 0 else self.matrix_b

    def _active_matrix(self) -> np.ndarray:
        return self._active_table().to_matrix()

    def current_matrix(self) -> np.ndarray:
        if self._result is not None:
            return self._result.matrix.copy()
        return self.matrix_a.to_matrix()

    def load_matrix(self, matrix: np.ndarray) -> None:
        self.matrix_a.set_matrix(matrix)
        self.input_tabs.setCurrentIndex(0)
        self._input_a_changed()

    def _update_active_matrix(self, *_args) -> None:
        if self.input_tabs.currentIndex() != 0:
            return
        try:
            values = self.matrix_a.to_matrix()
        except (TypeError, ValueError):
            return
        self.matrix_changed.emit(values, "Matrix A")

    def _input_a_changed(self, *_args) -> None:
        self._result = None
        self.status.setText("Matrix A changed; the pending result was cleared.")
        self._update_active_matrix()

    def _generate(self) -> None:
        try:
            matrix = generate_matrix(
                str(self.generator.currentData()),
                self.dimension.value(),
                seed=self.seed.value(),
            )
            self.matrix_a.set_matrix(matrix)
            self._result = None
            self.input_tabs.setCurrentIndex(0)
            self.status.setText(
                f"Generated {self.generator.currentText()} matrix with seed "
                f"{self.seed.value()}."
            )
            self.matrix_changed.emit(matrix, "Generated Matrix A")
        except (TypeError, ValueError, FloatingPointError) as error:
            self._show_error(str(error))

    def _import_matrix(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Import matrix",
            "",
            "Matrix files (*.csv *.txt *.npy);;All files (*.*)",
        )
        if not filename:
            return
        path = Path(filename)
        try:
            if path.suffix.lower() == ".txt":
                matrix = parse_matrix_text(path.read_text(encoding="utf-8-sig"))
            else:
                matrix = load_matrix_upload(path.name, path.read_bytes())
            self._active_table().set_matrix(matrix)
            if self.input_tabs.currentIndex() == 0:
                self._input_a_changed()
            else:
                self._update_active_matrix()
            self.status.setText(f"Imported {matrix.shape[0]}×{matrix.shape[1]} matrix.")
        except (OSError, TypeError, ValueError) as error:
            self._show_error(f"Unable to import matrix: {error}")

    def _export_matrix(self) -> None:
        try:
            matrix = self.current_matrix()
        except (TypeError, ValueError) as error:
            self._show_error(str(error))
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export matrix", "matrix.csv", "CSV files (*.csv);;Text files (*.txt)"
        )
        if not filename:
            return
        try:
            text = "\n".join(
                ",".join(str(complex(value)) for value in row) for row in matrix
            )
            Path(filename).write_text(text + "\n", encoding="utf-8")
            self.status.setText(f"Exported matrix to {filename}.")
        except OSError as error:
            self._show_error(f"Unable to export matrix: {error}")

    def _run_operation(self) -> None:
        try:
            matrix_a = self.matrix_a.to_matrix()
            operation = str(self.operation.currentData())
            matrix_b = (
                self.matrix_b.to_matrix()
                if operation
                in {
                    "add",
                    "subtract",
                    "multiply",
                    "kronecker",
                    "commutator",
                    "anticommutator",
                }
                else None
            )
            scalar = self.scalar.text()
            power = self.power.value()
        except (TypeError, ValueError) as error:
            self._show_error(str(error))
            return
        self.apply_button.setEnabled(False)
        self.status.setText("Calculating matrix result and diagnostics…")

        def task():
            result = execute_operation(
                operation,
                matrix_a,
                matrix_b,
                scalar=scalar,
                power=power,
            )
            properties, diagnostics = inspect_matrix(result.matrix)
            return result, properties.to_dict(), diagnostics, matrix_a, matrix_b

        self._worker = Worker(task)
        self._worker.signals.finished.connect(self._operation_finished)
        self._worker.signals.failed.connect(self._operation_failed)
        from PySide6.QtCore import QThreadPool

        QThreadPool.globalInstance().start(self._worker)

    def _operation_finished(self, payload: object) -> None:
        result, properties, diagnostics, matrix_a, matrix_b = payload
        self.apply_button.setEnabled(True)
        self._result = result
        self.result_table.set_matrix(result.matrix, read_only=True)
        report = {
            "Expression": result.expression,
            "Shape": result.matrix.shape,
            "QBED matrix properties": properties,
            "additional diagnostics": {
                key: self._summarize(value)
                for key, value in diagnostics.items()
            },
            "decomposition components": {
                name: self._summarize(value) for name, value in result.components
            },
            "notes": result.notes,
        }
        self.properties.setPlainText(pformat(report, sort_dicts=False, width=100))
        self.status.setText(f"Completed: {result.expression}.")
        self.matrix_changed.emit(result.matrix.copy(), result.expression)
        self.operation_completed.emit(
            result.matrix.copy(), result.expression, matrix_a, matrix_b
        )

    def _operation_failed(self, error: object) -> None:
        self.apply_button.setEnabled(True)
        self.status.setText("Operation failed; no result was produced.")
        self._show_error(f"Matrix operation failed: {error}")

    def _use_result_as_a(self) -> None:
        if self._result is None:
            self._show_error("Run a matrix operation before using its result.")
            return
        if (
            self._result.matrix.shape[0] > 128
            or self._result.matrix.shape[1] > 128
        ):
            self._show_error("The matrix editor is limited to dimensions of 128.")
            return
        self.matrix_a.set_matrix(self._result.matrix)
        self.input_tabs.setCurrentIndex(0)
        self._input_a_changed()

    def _show_error(self, message: str) -> None:
        QMessageBox.warning(self, "QBED Matrix Lab", message)

    @staticmethod
    def _summarize(value: object) -> object:
        if not isinstance(value, np.ndarray):
            return value
        if value.size <= 64:
            return np.array2string(value, threshold=64, max_line_width=100)
        return (
            f"array shape={value.shape}, dtype={value.dtype}, "
            f"Frobenius norm={np.linalg.norm(value):.6g}"
        )


__all__ = ["MatrixLabPage"]
