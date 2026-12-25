"""Circuit Explorer backed by actual Qiskit circuits and Matplotlib drawings."""

from __future__ import annotations

from pprint import pformat

import matplotlib
from matplotlib import pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
import numpy as np
import qiskit
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from qiskit import QuantumCircuit, qasm2, qpy
from qiskit.qasm2.exceptions import QASM2Error

from qbed.desktop.build_service import DesktopBuildResult
from qbed.visualization import circuit_text


class LogicalCircuitView(QWidget):
    """Pedagogical structural summary, explicitly separate from executable code."""

    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        self.notice = QLabel(
            "Explanatory logical view only — this is not an executable Qiskit circuit."
        )
        self.notice.setObjectName("logicalViewNotice")
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)
        self.description = QPlainTextEdit()
        self.description.setReadOnly(True)
        self.description.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        layout.addWidget(self.description, 1)

    def set_description(self, description: str) -> None:
        self.description.setPlainText(description)


class CircuitPane(QWidget):
    SEGMENT_OPERATION_LIMIT = 18

    def __init__(self) -> None:
        super().__init__()
        self.circuit: QuantumCircuit | None = None
        self.current_segment_circuit: QuantumCircuit | None = None
        self.figure = None
        self._segment_ranges: list[tuple[int, int]] = []
        self._toolbar: NavigationToolbar2QT | None = None
        self._canvas: FigureCanvasQTAgg | None = None
        self.layout_box = QVBoxLayout(self)
        self.status = QLabel("Build or open a circuit to explore it.")
        self.status.setWordWrap(True)
        self.layout_box.addWidget(self.status)
        self.tabs = QTabWidget()
        self.layout_box.addWidget(self.tabs, 1)
        self.logical_view = LogicalCircuitView()
        self.tabs.addTab(self.logical_view, "Logical / structure")
        self.diagram_page = QWidget()
        self.diagram_layout = QVBoxLayout(self.diagram_page)
        segment_controls = QHBoxLayout()
        self.previous_segment = QPushButton("Previous window")
        self.previous_segment.clicked.connect(self._previous_segment)
        self.segment_selector = QComboBox()
        self.segment_selector.currentIndexChanged.connect(self._display_segment)
        self.segment_label = QLabel("No circuit")
        self.next_segment = QPushButton("Next window")
        self.next_segment.clicked.connect(self._next_segment)
        segment_controls.addWidget(self.previous_segment)
        segment_controls.addWidget(self.segment_selector)
        segment_controls.addWidget(self.segment_label, 1)
        segment_controls.addWidget(self.next_segment)
        self.diagram_layout.addLayout(segment_controls)
        self.diagram_status = QLabel(
            "Each drawing window shows a range from the original circuit."
        )
        self.diagram_status.setWordWrap(True)
        self.diagram_layout.addWidget(self.diagram_status)
        self.toolbar_layout = QHBoxLayout()
        self.diagram_layout.addLayout(self.toolbar_layout)
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.diagram_layout.addWidget(self.scroll_area, 1)
        self.text_page = QPlainTextEdit()
        self.text_page.setReadOnly(True)
        self.text_page.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.tabs.addTab(self.diagram_page, "Qiskit diagram")
        self.tabs.addTab(self.text_page, "Qiskit text")

    @staticmethod
    def _register_summary(circuit: QuantumCircuit) -> str:
        lines = []
        for register in circuit.qregs:
            indices = [
                circuit.find_bit(qubit).index
                for qubit in register
            ]
            if len(indices) <= 12:
                qubits = ", ".join(
                    f"{register.name}[{local}]=q{physical}"
                    for local, physical in enumerate(indices)
                )
            else:
                qubits = (
                    f"{register.name}[0..{len(indices) - 1}], "
                    f"physical q{indices[0]}..q{indices[-1]}"
                )
            lines.append(f"Quantum register {register.name}: {qubits}")
        for register in circuit.cregs:
            lines.append(f"Classical register {register.name}: {len(register)} bits")
        return "\n".join(lines) if lines else "No named quantum registers."

    @classmethod
    def _structural_description(cls, circuit: QuantumCircuit) -> str:
        counts = circuit.count_ops()
        operation_summary = "\n".join(
            f"  {name}: {count}" for name, count in sorted(counts.items())
        )
        return (
            "Structural summary derived from the circuit shown in the other tabs.\n"
            "It is explanatory only and must not be interpreted as an executable "
            "alternative circuit.\n\n"
            f"{cls._register_summary(circuit)}\n\n"
            f"Qubits: {circuit.num_qubits}\n"
            f"Operations: {circuit.size()}\n"
            f"Depth: {circuit.depth()}\n"
            f"Global phase: {circuit.global_phase}\n"
            f"Operation counts:\n{operation_summary or '  (empty circuit)'}"
        )

    @staticmethod
    def _segment_circuit(
        circuit: QuantumCircuit, start: int, stop: int
    ) -> QuantumCircuit:
        segment = circuit.copy_empty_like()
        segment.global_phase = 0
        for instruction in circuit.data[start:stop]:
            segment.append(
                instruction.operation,
                instruction.qubits,
                instruction.clbits,
            )
        return segment

    def set_circuit(
        self,
        circuit: QuantumCircuit,
        *,
        logical_description: str | None = None,
    ) -> None:
        self.circuit = circuit
        self.text_page.setPlainText(circuit_text(circuit, max_characters=200_000))
        self.logical_view.set_description(
            logical_description or self._structural_description(circuit)
        )
        operation_count = len(circuit.data)
        self._segment_ranges = [
            (start, min(start + self.SEGMENT_OPERATION_LIMIT, operation_count))
            for start in range(0, operation_count, self.SEGMENT_OPERATION_LIMIT)
        ] or [(0, 0)]
        self.segment_selector.blockSignals(True)
        self.segment_selector.clear()
        for index, (start, stop) in enumerate(self._segment_ranges, start=1):
            self.segment_selector.addItem(
                f"Window {index} · ops {start + 1}–{stop}"
            )
        self.segment_selector.setCurrentIndex(0)
        self.segment_selector.blockSignals(False)
        self._display_segment(0)
        self.status.setText(
            f"{circuit.num_qubits} qubits · {circuit.size()} operations · "
            f"depth {circuit.depth()} · {self._register_summary(circuit)} · "
            f"Qiskit {qiskit.__version__} · "
            f"QPY format {qpy.QPY_VERSION} · OpenQASM 2.0 · "
            f"Matplotlib {matplotlib.__version__}."
        )
        self.tabs.setCurrentWidget(self.diagram_page)

    def _clear_rendered_segment(self) -> None:
        old_canvas = self.scroll_area.takeWidget()
        if old_canvas is not None:
            old_canvas.deleteLater()
        while self.toolbar_layout.count():
            item = self.toolbar_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._canvas = None
        self._toolbar = None
        self.figure = None
        self.current_segment_circuit = None

    def _display_segment(self, index: int) -> None:
        if self.circuit is None or not self._segment_ranges:
            return
        start, stop = self._segment_ranges[index]
        self._clear_rendered_segment()
        try:
            segment = self._segment_circuit(self.circuit, start, stop)
            figure = segment.draw(
                output="mpl",
                fold=-1,
                idle_wires=False,
            )
            plt.close(figure)
            operation_count = stop - start
            width = max(8.0, min(16.0, 4.0 + 0.42 * operation_count))
            height = max(2.8, min(10.0, 1.8 + 0.72 * self.circuit.num_qubits))
            figure.set_size_inches(width, height, forward=True)
            canvas = FigureCanvasQTAgg(figure)
            canvas.setMinimumSize(
                int(width * figure.dpi),
                int(height * figure.dpi),
            )
            toolbar = NavigationToolbar2QT(canvas, self.diagram_page)
            self.toolbar_layout.addWidget(toolbar)
            self.scroll_area.setWidget(canvas)
            self.figure = figure
            self._canvas = canvas
            self._toolbar = toolbar
            self.current_segment_circuit = segment
            self.segment_label.setText(
                f"Window {index + 1}/{len(self._segment_ranges)} · "
                f"operations {start + 1}–{stop} of {len(self.circuit.data)}"
            )
            self.diagram_status.setText(
                "Segment drawing from the original circuit; full-circuit metrics, "
                "QASM, and QPY exports still use the unchanged circuit."
            )
            self.previous_segment.setEnabled(index > 0)
            self.next_segment.setEnabled(index + 1 < len(self._segment_ranges))
        except (ImportError, RuntimeError, ValueError) as error:
            self.diagram_status.setText(
                "The Qiskit text diagram is available; graphical drawing failed: "
                f"{error}"
            )
            self.tabs.setCurrentWidget(self.text_page)

    def _previous_segment(self) -> None:
        index = self.segment_selector.currentIndex()
        if index > 0:
            self.segment_selector.setCurrentIndex(index - 1)

    def _next_segment(self) -> None:
        index = self.segment_selector.currentIndex()
        if index + 1 < len(self._segment_ranges):
            self.segment_selector.setCurrentIndex(index + 1)

    def save_png(self, filename: str) -> None:
        if self.figure is None:
            raise ValueError("No visible circuit segment is available to export.")
        self.figure.savefig(filename, dpi=180, bbox_inches="tight")


class CircuitExplorerPage(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.source_circuit: QuantumCircuit | None = None
        self.transpiled_circuit: QuantumCircuit | None = None
        self.source_pane = CircuitPane()
        self.transpiled_pane = CircuitPane()
        self.logical_view = LogicalCircuitView()
        root = QVBoxLayout(self)
        title = QLabel("Circuit Explorer")
        title.setObjectName("pageTitle")
        root.addWidget(title)
        self.summary = QLabel("No block encoding loaded.")
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        actions = QHBoxLayout()
        self.version_select = QTabWidget()
        self.version_select.addTab(self.logical_view, "Logical / structure")
        self.version_select.addTab(self.source_pane, "Qiskit source")
        self.version_select.addTab(self.transpiled_pane, "After transpilation")
        self.version_select.currentChanged.connect(self._view_changed)
        self.export_image = QPushButton(
            f"Export visible PNG segment · Matplotlib {matplotlib.__version__}"
        )
        self.export_image.clicked.connect(self._export_png)
        self.export_qasm = QPushButton("Export selected circuit · OpenQASM 2.0")
        self.export_qasm.clicked.connect(self._export_qasm)
        self.export_qpy = QPushButton(
            f"Export selected circuit · QPY {qpy.QPY_VERSION}"
        )
        self.export_qpy.clicked.connect(self._export_qpy)
        actions.addWidget(self.export_image)
        actions.addWidget(self.export_qasm)
        actions.addWidget(self.export_qpy)
        actions.addStretch(1)
        root.addLayout(actions)
        root.addWidget(self.version_select, 1)
        self.metrics = QTableWidget(0, 3)
        self.metrics.setHorizontalHeaderLabels(["Metric", "Before", "After"])
        self.metrics.horizontalHeader().setStretchLastSection(True)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        details = QTabWidget()
        details.addTab(self.metrics, "Circuit metrics")
        details.addTab(self.report, "Verification and method details")
        root.addWidget(details, 1)
        self._view_changed(self.version_select.currentIndex())

    def set_result(self, result: DesktopBuildResult) -> None:
        self.source_circuit = result.encoding.circuit
        self.transpiled_circuit = result.transpiled_circuit
        logical_description = (
            "Block-encoding structure; explanatory metadata, not an executable "
            "circuit.\n\n"
            f"Builder: {result.encoding.method_id}\n"
            f"Normalization: α = {result.encoding.alpha:.12g}\n"
            f"Logical system qubits (low-to-high): "
            f"{result.encoding.system_qubits}\n"
            f"Encoding ancillas: {result.encoding.ancilla_qubits}\n"
            f"Source circuit: {result.encoding.circuit.num_qubits} qubits, "
            f"{result.encoding.circuit.size()} operations, "
            f"depth {result.encoding.circuit.depth()}\n"
            f"Transpiled circuit: {result.transpiled_circuit.num_qubits} qubits, "
            f"{result.transpiled_circuit.size()} operations, "
            f"depth {result.transpiled_circuit.depth()}\n\n"
            "Use the separate Qiskit source and after-transpilation tabs for the "
            "actual circuits. Circuit metrics are computed from those original "
            "circuit objects."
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
        self.summary.setText(
            f"{result.encoding.method_id} · α={result.encoding.alpha:.10g} · "
            f"system qubits={len(result.encoding.system_qubits)} · "
            f"ancillas={len(result.encoding.ancilla_qubits)} · "
            f"status={result.status} · exact metadata={result.encoding.exact} · "
            f"certified error bound={result.encoding.error_bound}"
        )
        self._set_metrics(result)
        self.version_select.setCurrentIndex(0)
        self._view_changed(0)
        self.report.setPlainText(
            pformat(
                {
                    "source verification": {
                        "status": result.source_verification.status,
                        "unitarity error": result.source_verification.unitarity_error,
                        "block error, absolute": result.source_verification.block_error,
                        "relative error": result.source_verification.relative_error,
                        "tolerance": result.source_verification.tolerance,
                        "theoretical error bound, absolute": (
                            result.source_verification.theoretical_error_bound
                        ),
                        "warnings": result.source_verification.warnings,
                    },
                    "transpiled verification": {
                        "status": result.transpiled_verification.status,
                        "unitarity error": (
                            result.transpiled_verification.unitarity_error
                        ),
                        "block error, absolute": (
                            result.transpiled_verification.block_error
                        ),
                        "relative error": (
                            result.transpiled_verification.relative_error
                        ),
                        "tolerance": result.transpiled_verification.tolerance,
                        "warnings": result.transpiled_verification.warnings,
                    },
                    "normalization alpha": result.encoding.alpha,
                    "exactness metadata": result.encoding.exact,
                    "error bound absolute": result.encoding.error_bound,
                    "register partition": {
                        "system_qubits": result.encoding.system_qubits,
                        "ancilla_qubits": result.encoding.ancilla_qubits,
                    },
                    "method diagnostics": result.method_diagnostics,
                    "warnings": result.warnings,
                    "qiskit version": result.qiskit_version,
                    "benchmark configuration": result.benchmark_config,
                },
                sort_dicts=False,
                width=100,
            )
        )

    def set_saved(
        self,
        circuit: QuantumCircuit,
        transpiled_circuit: QuantumCircuit,
        metadata: dict[str, object],
    ) -> None:
        self.source_circuit = circuit
        self.transpiled_circuit = transpiled_circuit
        logical_description = (
            "Saved block-encoding structure; explanatory metadata, not an "
            "executable circuit.\n\n"
            f"Method: {metadata.get('method_id')}\n"
            f"Normalization: α = {metadata.get('alpha')}\n"
            f"System qubits (low-to-high): {metadata.get('system_qubits')}\n"
            f"Ancilla qubits: {metadata.get('ancilla_qubits')}\n"
            f"Source circuit: {circuit.num_qubits} qubits, {circuit.size()} "
            f"operations, depth {circuit.depth()}\n"
            f"Transpiled circuit: {transpiled_circuit.num_qubits} qubits, "
            f"{transpiled_circuit.size()} operations, depth {transpiled_circuit.depth()}"
        )
        self.logical_view.set_description(logical_description)
        self.source_pane.set_circuit(
            circuit, logical_description=logical_description
        )
        self.transpiled_pane.set_circuit(
            transpiled_circuit, logical_description=logical_description
        )
        self.summary.setText(
            f"Saved experiment {metadata.get('name')} · "
            f"{metadata.get('method_id')} · α={metadata.get('alpha')} · "
            f"status={metadata.get('status')}"
        )
        source = metadata.get("source_metrics")
        transpiled = metadata.get("transpiled_metrics")
        rows = (
            ("Total qubits", "qubits"),
            ("System qubits", "system_qubits"),
            ("Ancilla qubits", "ancilla_qubits"),
            ("1-qubit gates", "one_qubit_gates"),
            ("2-qubit gates", "two_qubit_gates"),
            ("Multi-qubit gates", "multi_qubit_gates"),
            ("Depth", "depth"),
            ("2-qubit depth", "two_qubit_depth"),
            ("Circuit size", "size"),
            ("Gate counts", "gate_counts"),
        )
        if isinstance(source, dict) and isinstance(transpiled, dict):
            self.metrics.setRowCount(len(rows))
            for row, (label, key) in enumerate(rows):
                self.metrics.setItem(row, 0, QTableWidgetItem(label))
                self.metrics.setItem(
                    row, 1, QTableWidgetItem(str(source.get(key, "—")))
                )
                self.metrics.setItem(
                    row, 2, QTableWidgetItem(str(transpiled.get(key, "—")))
                )
            self.metrics.resizeColumnsToContents()
        else:
            self.metrics.setRowCount(0)
        self.report.setPlainText(pformat(metadata, sort_dicts=False, width=100))
        self.version_select.setCurrentIndex(0)
        self._view_changed(0)

    def _set_metrics(self, result: DesktopBuildResult) -> None:
        rows = (
            ("Total qubits", result.source_metrics.qubits, result.transpiled_metrics.qubits),
            ("System qubits", result.source_metrics.system_qubits, result.transpiled_metrics.system_qubits),
            ("Ancilla qubits", result.source_metrics.ancilla_qubits, result.transpiled_metrics.ancilla_qubits),
            ("1-qubit gates", result.source_metrics.one_qubit_gates, result.transpiled_metrics.one_qubit_gates),
            ("2-qubit gates", result.source_metrics.two_qubit_gates, result.transpiled_metrics.two_qubit_gates),
            ("Multi-qubit gates", result.source_metrics.multi_qubit_gates, result.transpiled_metrics.multi_qubit_gates),
            ("Depth", result.source_metrics.depth, result.transpiled_metrics.depth),
            ("2-qubit depth", result.source_metrics.two_qubit_depth, result.transpiled_metrics.two_qubit_depth),
            ("Circuit size", result.source_metrics.size, result.transpiled_metrics.size),
            ("Gate counts", result.source_metrics.gate_counts, result.transpiled_metrics.gate_counts),
            ("Construction time (s)", result.construction_seconds, "—"),
            ("Transpilation time (s)", "—", result.transpilation_seconds),
            ("Basis gates", "—", result.benchmark_config.basis_gates),
            ("Optimization level", "—", result.benchmark_config.optimization_level),
            ("Transpiler seed", "—", result.benchmark_config.seed_transpiler),
            ("Qiskit version", result.qiskit_version, result.qiskit_version),
        )
        self.metrics.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                self.metrics.setItem(row, column, QTableWidgetItem(str(value)))
        self.metrics.resizeColumnsToContents()

    def _active_pane(self) -> CircuitPane:
        return (
            self.source_pane
            if self.version_select.currentIndex() == 1
            else self.transpiled_pane
        )

    def _view_changed(self, index: int) -> None:
        has_circuit_view = index in (1, 2)
        self.export_image.setEnabled(has_circuit_view)
        self.export_qasm.setEnabled(has_circuit_view)
        self.export_qpy.setEnabled(has_circuit_view)

    def _export_png(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export visible circuit segment",
            "qbed-circuit-segment.png",
            "PNG image (*.png)",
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
            "qbed-circuit.qasm",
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
                f"OpenQASM 2.0 cannot faithfully represent this circuit: {error}.",
            )

    def _export_qpy(self) -> None:
        circuit = self._active_pane().circuit
        if circuit is None:
            QMessageBox.information(self, "Circuit export", "No circuit is loaded.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export selected Qiskit circuit",
            "qbed-circuit.qpy",
            "Qiskit circuit files (*.qpy)",
        )
        if not filename:
            return
        try:
            with open(filename, "wb") as stream:
                qpy.dump(circuit, stream)
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self, "QPY export", str(error))

__all__ = ["CircuitExplorerPage"]
