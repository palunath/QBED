"""Three-circuit user interface for matrix addition by LCU."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import matplotlib
from PySide6.QtCore import QThreadPool, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qiskit import QuantumCircuit, qasm2, qpy
from qiskit.qasm2.exceptions import QASM2Error

from qbed.desktop.build_service import DesktopBuildResult, DesktopCircuitMetrics
from qbed.desktop.circuit_explorer import CircuitPane
from qbed.desktop.circuit_explorer import LogicalCircuitView
from qbed.desktop.matrix_editor import MatrixTableWidget
from qbed.desktop.qt_support import Worker
from qbed.desktop.quantum_addition import (
    QuantumAdditionResult,
    build_quantum_addition,
)
from qbed.desktop.settings_page import DesktopSettings
from qbed.web.matrix_input import load_matrix_upload, parse_matrix_text
from qbed.verifier import VerificationReport


class AdditionResultPanel(QWidget):
    """One matrix/circuit result, with before/after metrics and circuit exports."""

    def __init__(self, *, include_lcu_components: bool = False) -> None:
        super().__init__()
        self._panes: QTabWidget
        root = QVBoxLayout(self)
        self.summary = QLabel("Build the LCU addition to display this result.")
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        splitter = QSplitter()
        self.matrix_view = MatrixTableWidget(2, 2)
        self.matrix_view.set_matrix(np.zeros((2, 2)), read_only=True)
        splitter.addWidget(self.matrix_view)
        self._panes = QTabWidget()
        self.logical_view = LogicalCircuitView()
        self._panes.addTab(self.logical_view, "Logical / structure")
        self.source_pane = CircuitPane()
        self.transpiled_pane = CircuitPane()
        self._panes.addTab(self.source_pane, "Qiskit source")
        self._panes.addTab(self.transpiled_pane, "After transpilation")
        self.preparation_pane: CircuitPane | None = None
        self.select_pane: CircuitPane | None = None
        self.unpreparation_pane: CircuitPane | None = None
        self.components_tabs: QTabWidget | None = None
        if include_lcu_components:
            self.preparation_pane = CircuitPane()
            self.select_pane = CircuitPane()
            self.unpreparation_pane = CircuitPane()
            self.components_tabs = QTabWidget()
            self.components_tabs.addTab(self.preparation_pane, "PREP")
            self.components_tabs.addTab(self.select_pane, "SELECT")
            self.components_tabs.addTab(self.unpreparation_pane, "PREP†")
            self._panes.addTab(self.components_tabs, "LCU components")
        splitter.addWidget(self._panes)
        splitter.setSizes([320, 900])
        root.addWidget(splitter, 1)

        actions = QHBoxLayout()
        self.export_png_button = QPushButton(
            f"Export visible PNG segment · Matplotlib {matplotlib.__version__}"
        )
        self.export_png_button.clicked.connect(self._export_png)
        self.export_qasm_button = QPushButton(
            "Export selected circuit · OpenQASM 2.0"
        )
        self.export_qasm_button.clicked.connect(self._export_qasm)
        self.export_qpy_button = QPushButton(
            f"Export selected circuit · QPY {qpy.QPY_VERSION}"
        )
        self.export_qpy_button.clicked.connect(self._export_qpy)
        self._panes.currentChanged.connect(self._update_export_buttons)
        for pane in (
            self.source_pane,
            self.transpiled_pane,
            self.preparation_pane,
            self.select_pane,
            self.unpreparation_pane,
        ):
            if pane is not None:
                pane.tabs.currentChanged.connect(self._update_export_buttons)
        actions.addWidget(self.export_png_button)
        actions.addWidget(self.export_qasm_button)
        actions.addWidget(self.export_qpy_button)
        actions.addStretch(1)
        root.addLayout(actions)

        self.metrics = QTableWidget(0, 3)
        self.metrics.setHorizontalHeaderLabels(["Metric", "Before", "After"])
        self.metrics.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.metrics)
        self._update_export_buttons()

    def _active_pane(self) -> CircuitPane:
        widget = self._panes.currentWidget()
        if widget is self.components_tabs and self.components_tabs is not None:
            widget = self.components_tabs.currentWidget()
        if not isinstance(widget, CircuitPane):
            raise ValueError("Select a Qiskit circuit view before exporting.")
        return widget

    def _update_export_buttons(self, *_args) -> None:
        widget = self._panes.currentWidget()
        if widget is self.components_tabs and self.components_tabs is not None:
            widget = self.components_tabs.currentWidget()
        pane = widget if isinstance(widget, CircuitPane) else None
        self.export_png_button.setEnabled(
            pane is not None and pane.figure is not None
        )
        has_circuit = pane is not None and pane.circuit is not None
        self.export_qasm_button.setEnabled(has_circuit)
        self.export_qpy_button.setEnabled(has_circuit)

    def _export_png(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export circuit diagram", "qbed-addition-circuit.png", "PNG (*.png)"
        )
        if not filename:
            return
        try:
            self._active_pane().save_png(filename)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "Circuit export", str(error))

    def _export_qasm(self) -> None:
        circuit = self._active_pane().circuit
        if circuit is None:
            QMessageBox.information(self, "Circuit export", "No circuit is loaded.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export circuit as OpenQASM 2",
            "qbed-addition-circuit.qasm",
            "OpenQASM files (*.qasm)",
        )
        if not filename:
            return
        try:
            qasm = qasm2.dumps(circuit)
            qasm2.loads(qasm)
            with open(filename, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(qasm)
        except (OSError, QASM2Error, ValueError, RuntimeError) as error:
            QMessageBox.warning(
                self,
                "QASM export",
                f"OpenQASM 2 cannot faithfully represent this circuit: {error}. "
                "Use QPY export to preserve the Qiskit circuit.",
            )

    def save_qpy(self, filename: str) -> None:
        circuit = self._active_pane().circuit
        if circuit is None:
            raise ValueError("No circuit is loaded.")
        with open(filename, "wb") as stream:
            qpy.dump(circuit, stream)

    def _export_qpy(self) -> None:
        if self._active_pane().circuit is None:
            QMessageBox.information(self, "Circuit export", "No circuit is loaded.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export selected Qiskit circuit",
            "qbed-addition-circuit.qpy",
            "Qiskit circuit files (*.qpy)",
        )
        if not filename:
            return
        try:
            self.save_qpy(filename)
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "QPY export", str(error))

    @staticmethod
    def _error_values(
        report: VerificationReport, alpha: float
    ) -> tuple[str, str, str, str, str]:
        spectral_abs = report.block_error
        difference = report.difference_matrix
        frobenius_abs = (
            float(np.linalg.norm(difference, ord="fro"))
            if difference is not None
            else None
        )
        spectral_normalized = spectral_abs / alpha if spectral_abs is not None else None
        frobenius_normalized = (
            frobenius_abs / alpha if frobenius_abs is not None else None
        )
        return (
            report.status,
            str(spectral_abs),
            str(spectral_normalized),
            str(frobenius_abs),
            str(frobenius_normalized),
        )

    def _set_metrics(
        self,
        source_metrics: DesktopCircuitMetrics,
        transpiled_metrics: DesktopCircuitMetrics,
        source_verification: VerificationReport,
        transpiled_verification: VerificationReport,
        alpha: float,
    ) -> None:
        rows = [
            ("Total qubits", source_metrics.qubits, transpiled_metrics.qubits),
            ("System qubits", source_metrics.system_qubits, transpiled_metrics.system_qubits),
            ("Ancilla qubits", source_metrics.ancilla_qubits, transpiled_metrics.ancilla_qubits),
            ("Gates", source_metrics.size, transpiled_metrics.size),
            ("Two-qubit gates", source_metrics.two_qubit_gates, transpiled_metrics.two_qubit_gates),
            ("Depth", source_metrics.depth, transpiled_metrics.depth),
            (
                "Unitarity residual",
                source_verification.unitarity_error,
                transpiled_verification.unitarity_error,
            ),
        ]
        source_errors = self._error_values(source_verification, alpha)
        transpiled_errors = self._error_values(transpiled_verification, alpha)
        error_labels = (
            "Verification status",
            "Spectral error, absolute",
            "Spectral error, divided by alpha",
            "Frobenius error, absolute",
            "Frobenius error, divided by alpha",
        )
        rows.extend(
            (label, source_value, transpiled_value)
            for label, source_value, transpiled_value in zip(
                error_labels, source_errors, transpiled_errors
            )
        )
        self.metrics.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                self.metrics.setItem(row, column, QTableWidgetItem(str(value)))
        self.metrics.resizeColumnsToContents()

    def set_build_result(self, result: DesktopBuildResult, matrix: np.ndarray) -> None:
        self.matrix_view.set_matrix(matrix, read_only=True)
        logical_description = (
            "Block-encoding structure; explanatory metadata, not an executable "
            "circuit.\n\n"
            f"Builder: {result.encoding.method_id}\n"
            f"Matrix dimensions: {matrix.shape}\n"
            f"Normalization: α = {result.encoding.alpha:.12g}\n"
            f"System qubits (low-to-high): {result.encoding.system_qubits}\n"
            f"Block-encoding ancillas: {result.encoding.ancilla_qubits}\n"
            "The adjacent source and transpilation tabs display the actual "
            "Qiskit circuits."
        )
        self.logical_view.set_description(logical_description)
        self.source_pane.set_circuit(
            result.encoding.circuit,
            logical_description=logical_description,
        )
        self.transpiled_pane.set_circuit(
            result.transpiled_circuit,
            logical_description=logical_description,
        )
        warnings = "\n".join(result.warnings) or "No additional builder warnings."
        self.summary.setText(
            f"Matrix shape {matrix.shape} · builder {result.encoding.method_id} · "
            f"α={result.encoding.alpha:.12g} · "
            f"system={len(result.encoding.system_qubits)} · "
            f"ancillas={len(result.encoding.ancilla_qubits)} · "
            f"total={result.encoding.num_qubits} · "
            f"verification={result.status} (numerical tolerance, not a proof).\n"
            f"{warnings}"
        )
        self._set_metrics(
            result.source_metrics,
            result.transpiled_metrics,
            result.source_verification,
            result.transpiled_verification,
            result.encoding.alpha,
        )
        self._panes.setCurrentIndex(1)

    def set_addition_result(self, result: QuantumAdditionResult) -> None:
        if (
            self.preparation_pane is None
            or self.select_pane is None
            or self.unpreparation_pane is None
            or self.components_tabs is None
        ):
            raise RuntimeError("The LCU component panels have not been configured.")
        self.matrix_view.set_matrix(result.matrix_sum, read_only=True)
        alpha_a = result.encoding_a.encoding.alpha
        alpha_b = result.encoding_b.encoding.alpha
        alpha_c = result.alpha_theoretical
        selection_qubit = len(result.system_qubits)
        logical_description = (
            "This is a pedagogical schematic derived from the actual LCU result, "
            "not a separately executable circuit.\n\n"
            f"System register: {len(result.system_qubits)} qubits "
            f"{result.system_qubits}.\n"
            f"Selection ancilla: q{selection_qubit}.\n"
            f"Block-encoding work ancillas: {result.ancilla_qubits[1:]} "
            f"({len(result.ancilla_qubits) - 1} qubits; zero-padded between branches).\n\n"
            f"Temporal circuit order: PREP → SELECT(U_A,U_B) → PREP†.\n"
            f"PREP: |0⟩ → √(α_A/α_C)|0⟩ + √(α_B/α_C)|1⟩, "
            f"with α_A={alpha_a:.12g}, α_B={alpha_b:.12g}, "
            f"α_C=α_A+α_B={alpha_c:.12g}.\n\n"
            f"SELECT: selection |0> applies U_A from {result.encoding_a.encoding.method_id} "
            f"to the system and {len(result.encoding_a.encoding.ancilla_qubits)} "
            f"work ancilla(s); selection |1> applies U_B from "
            f"{result.encoding_b.encoding.method_id} to the system and "
            f"{len(result.encoding_b.encoding.ancilla_qubits)} work ancilla(s).\n\n"
            "PREP† unprepares the selection ancilla. The encoded block is "
            "α_A/α_C · B(U_A) + α_B/α_C · B(U_B) = (A+B)/α_C.\n\n"
            "The source and transpiled tabs show the actual Qiskit circuits. "
            "The component tab shows the actual PREP, SELECT and PREP† "
            "subcircuits; no circuit was reconstructed for display."
        )
        self.logical_view.set_description(logical_description)
        self.source_pane.set_circuit(
            result.circuit,
            logical_description=logical_description,
        )
        self.transpiled_pane.set_circuit(
            result.transpiled_circuit,
            logical_description=logical_description,
        )
        self.preparation_pane.set_circuit(result.preparation_circuit)
        self.select_pane.set_circuit(result.select_circuit)
        self.unpreparation_pane.set_circuit(result.unpreparation_circuit)
        warnings = "\n".join(result.warnings)
        self.summary.setText(
            f"Classical C=A+B; circuit is PREP†·SELECT(U_A,U_B)·PREP, not a "
            f"direct encoding of C. α_C=α_A+α_B="
            f"{result.alpha_theoretical:.12g} · system={len(result.system_qubits)} · "
            f"ancillas={len(result.ancilla_qubits)} · total={result.circuit.num_qubits} · "
            f"status={result.status} · exact=False · no certified error bound.\n"
            f"{warnings}"
        )
        self._set_metrics(
            result.source_metrics,
            result.transpiled_metrics,
            result.source_verification,
            result.transpiled_verification,
            result.alpha_theoretical,
        )
        self._panes.setCurrentIndex(1)
        self.components_tabs.setCurrentIndex(0)


class QuantumAdditionLabPage(QWidget):
    """Dedicated, addition-only UI for three real block-encoding circuits."""

    result_ready = Signal(object)

    def __init__(
        self, settings_provider: Callable[[], DesktopSettings]
    ) -> None:
        super().__init__()
        self.settings_provider = settings_provider
        self._worker: Worker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        title = QLabel("Quantum Addition Lab")
        title.setObjectName("pageTitle")
        root.addWidget(title)
        description = QLabel(
            "Edit A and B, compute the classical matrix C=A+B, then build three "
            "encodings. The sum circuit is a linear combination of unitaries "
            "(LCU), not a juxtaposition of U_A and U_B and not a direct encoding "
            "of the summed matrix."
        )
        description.setWordWrap(True)
        root.addWidget(description)

        inputs = QSplitter()
        self.matrix_a = MatrixTableWidget(2, 2)
        self.matrix_b = MatrixTableWidget(2, 2)
        self.matrix_a.set_matrix(np.diag([1.0, 0.5]))
        self.matrix_b.set_matrix(np.diag([0.25, -0.25]))
        inputs.addWidget(self._input_panel("Matrix A", self.matrix_a, "A"))
        inputs.addWidget(self._input_panel("Matrix B", self.matrix_b, "B"))
        root.addWidget(inputs)

        self.build_button = QPushButton("Compute A+B and build all three circuits")
        self.build_button.setObjectName("primaryButton")
        self.build_button.clicked.connect(self._build)
        root.addWidget(self.build_button)
        self.status = QLabel("Enter equal-size square matrices to begin.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        self.results = QTabWidget()
        self.panel_a = AdditionResultPanel()
        self.panel_b = AdditionResultPanel()
        self.panel_sum = AdditionResultPanel(include_lcu_components=True)
        self.results.addTab(self.panel_a, "A → U_A")
        self.results.addTab(self.panel_b, "B → U_B")
        self.results.addTab(self.panel_sum, "A+B → U_sum (LCU)")
        root.addWidget(self.results, 1)

    def _input_panel(
        self, title: str, table: MatrixTableWidget, matrix_name: str
    ) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel(title))
        actions = QHBoxLayout()
        import_button = QPushButton(f"Import {matrix_name} (CSV/NPY/TXT)")
        import_button.clicked.connect(
            lambda _checked=False, target=table, label=matrix_name: self._import_matrix(
                target, label
            )
        )
        actions.addWidget(import_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        layout.addWidget(table)
        return panel

    def _import_matrix(self, table: MatrixTableWidget, label: str) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            f"Import matrix {label}",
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
            table.set_matrix(matrix)
            self.status.setText(f"Imported {label} with shape {matrix.shape}.")
        except (OSError, TypeError, ValueError) as error:
            self.status.setText(f"Unable to import matrix {label}: {error}")

    def _build(self) -> None:
        try:
            matrix_a = self.matrix_a.to_matrix()
            matrix_b = self.matrix_b.to_matrix()
            settings: DesktopSettings = self.settings_provider()
        except (TypeError, ValueError) as error:
            self.status.setText(f"Invalid matrix or settings: {error}")
            return
        if matrix_a.shape != matrix_b.shape:
            self.status.setText(
                f"Matrix dimensions must match for addition: "
                f"{matrix_a.shape} and {matrix_b.shape}."
            )
            return
        with np.errstate(over="ignore", invalid="ignore"):
            matrix_sum = matrix_a + matrix_b
        if not np.all(np.isfinite(matrix_sum)):
            self.status.setText("A + B is not finite in complex128.")
            return
        self.panel_a.matrix_view.set_matrix(matrix_a, read_only=True)
        self.panel_b.matrix_view.set_matrix(matrix_b, read_only=True)
        self.panel_sum.matrix_view.set_matrix(matrix_sum, read_only=True)
        self.panel_sum.summary.setText(
            "Classical matrix sum C=A+B; the LCU circuit is being constructed."
        )
        self.build_button.setEnabled(False)
        self.status.setText(
            "Building U_A, U_B, and the PREP–SELECT–PREP† LCU circuit; "
            "independent dense verification is running locally…"
        )

        def task() -> QuantumAdditionResult:
            return build_quantum_addition(
                matrix_a,
                matrix_b,
                benchmark_config=settings.benchmark,
                verification_tolerance=settings.verification_tolerance,
                max_dense_qubits=settings.max_dense_qubits,
            )

        self._worker = Worker(task)
        self._worker.signals.finished.connect(self._build_finished)
        self._worker.signals.failed.connect(self._build_failed)
        QThreadPool.globalInstance().start(self._worker)

    def _build_finished(self, result: QuantumAdditionResult) -> None:
        self.panel_a.set_build_result(result.encoding_a, result.matrix_a)
        self.panel_b.set_build_result(result.encoding_b, result.matrix_b)
        self.panel_sum.set_addition_result(result)
        self.status.setText(
            f"{result.status} · classical C=A+B · "
            f"LCU alpha_C (α_C)={result.alpha_theoretical:.12g} · "
            f"spectral error={result.source_verification.block_error} "
            "(absolute) · no exactness proof or certified error bound."
        )
        self.build_button.setEnabled(True)
        self.results.setCurrentIndex(2)
        self.result_ready.emit(result)

    def _build_failed(self, error: object) -> None:
        self.build_button.setEnabled(True)
        self.status.setText(f"Quantum addition construction failed: {error}")


__all__ = ["AdditionResultPanel", "QuantumAdditionLabPage"]
