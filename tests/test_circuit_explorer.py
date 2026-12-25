import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog
from qiskit import QuantumCircuit, QuantumRegister, qasm2, qpy
from qiskit.quantum_info import Operator

from qbed.desktop.build_service import build_block_encoding
from qbed.desktop.circuit_explorer import CircuitPane, CircuitExplorerPage
from qbed.desktop.quantum_addition import build_quantum_addition
from qbed.desktop.quantum_addition_lab import AdditionResultPanel


@pytest.fixture(scope="module")
def qapp():
    application = QApplication.instance() or QApplication([])
    yield application
    application.processEvents()


def test_short_circuit_has_logical_source_and_text_views(qapp):
    circuit = QuantumCircuit(1, name="short")
    circuit.h(0)
    circuit.rz(0.25, 0)

    pane = CircuitPane()
    pane.set_circuit(circuit)

    assert pane.circuit is circuit
    assert pane.segment_selector.count() == 1
    assert pane.current_segment_circuit.size() == circuit.size()
    assert pane.figure is not None
    assert "not an executable Qiskit circuit" in pane.logical_view.notice.text()
    assert "Structural summary" in pane.logical_view.description.toPlainText()
    assert "q: ┤ H ├" in pane.text_page.toPlainText()
    assert "1 qubits" in pane.status.text()


def test_long_multiregister_circuit_is_navigable_without_mutating_source(qapp):
    system = QuantumRegister(2, "system")
    ancilla = QuantumRegister(1, "ancilla")
    circuit = QuantumCircuit(system, ancilla, name="long")
    for index in range(10):
        circuit.h(system[0])
        circuit.cx(system[0], system[1])
        circuit.rz(0.1 * (index + 1), system[1])
        circuit.cx(ancilla[0], system[0])
    original_data = tuple(circuit.data)
    original_operator = Operator(circuit).data

    pane = CircuitPane()
    pane.set_circuit(circuit)

    assert pane.circuit is circuit
    assert pane.segment_selector.count() == 3
    assert pane.current_segment_circuit.size() == 18
    assert "Quantum register system:" in pane.logical_view.description.toPlainText()
    assert "Quantum register ancilla:" in pane.logical_view.description.toPlainText()
    assert "40 operations" in pane.status.text()

    pane.segment_selector.setCurrentIndex(2)
    qapp.processEvents()

    assert pane.current_segment_circuit.size() == 4
    assert "operations 37–40 of 40" in pane.segment_label.text()
    assert pane.previous_segment.isEnabled()
    assert pane.next_segment.isEnabled() is False
    assert tuple(circuit.data) == original_data
    assert np.array_equal(Operator(circuit).data, original_operator)


def test_lcu_views_use_actual_circuits_and_explain_distinct_ancillas(qapp):
    matrix_a = np.diag([1.0 + 0.25j, -0.5j])
    matrix_b = np.diag([0.25j, 0.5])
    result = build_quantum_addition(matrix_a, matrix_b)
    panel = AdditionResultPanel(include_lcu_components=True)

    panel.set_addition_result(result)
    qapp.processEvents()

    description = panel.logical_view.description.toPlainText()
    assert "PREP:" in description
    assert "SELECT:" in description
    assert "PREP†" in description
    assert "PREP → SELECT(U_A,U_B) → PREP†" in description
    assert "√(α_A/α_C)|0⟩ + √(α_B/α_C)|1⟩" in description
    assert "α_C=α_A+α_B" in description
    assert "Selection ancilla" in description
    assert "Block-encoding work ancillas" in description
    assert "not a separately executable circuit" in description
    assert panel.source_pane.circuit is result.circuit
    assert panel.transpiled_pane.circuit is result.transpiled_circuit
    assert panel.preparation_pane.circuit is result.preparation_circuit
    assert panel.select_pane.circuit is result.select_circuit
    assert panel.unpreparation_pane.circuit is result.unpreparation_circuit
    assert panel.preparation_pane.circuit.count_ops() == {"ry": 1}
    assert panel.unpreparation_pane.circuit.count_ops() == {"ry": 1}
    assert panel.metrics.item(0, 1).text() == str(result.source_metrics.qubits)
    assert panel.metrics.item(3, 2).text() == str(result.transpiled_metrics.size)


def test_circuit_explorer_preserves_circuits_metrics_and_exports(
    qapp, tmp_path, monkeypatch
):
    matrix = np.diag([0.75, -0.25j])
    result = build_block_encoding(matrix, "d2_diagonal")
    page = CircuitExplorerPage()
    page.set_result(result)
    qapp.processEvents()

    assert page.source_circuit is result.encoding.circuit
    assert page.transpiled_circuit is result.transpiled_circuit
    assert page.source_pane.circuit is result.encoding.circuit
    assert page.transpiled_pane.circuit is result.transpiled_circuit
    assert "α=" in page.summary.text()
    assert "Circuit size" == page.metrics.item(8, 0).text()
    assert page.metrics.item(8, 1).text() == str(result.source_metrics.size)
    assert page.metrics.item(8, 2).text() == str(result.transpiled_metrics.size)
    assert "QPY" in page.export_qpy.text()
    assert "OpenQASM 2.0" in page.export_qasm.text()
    assert "Matplotlib" in page.export_image.text()

    page.version_select.setCurrentIndex(1)
    qapp.processEvents()
    png_path = tmp_path / "visible-segment.png"
    qasm_path = tmp_path / "source.qasm"
    qpy_path = tmp_path / "source.qpy"
    destinations = iter((png_path, qasm_path, qpy_path))
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(next(destinations)), ""),
    )

    page.export_image.click()
    page.export_qasm.click()
    page.export_qpy.click()

    assert png_path.stat().st_size > 0
    with qasm_path.open(encoding="utf-8") as stream:
        restored_qasm = qasm2.loads(stream.read())
    with qpy_path.open("rb") as stream:
        restored_qpy = qpy.load(stream)[0]
    expected_operator = Operator(result.encoding.circuit).data
    assert np.allclose(Operator(restored_qasm).data, expected_operator)
    assert np.allclose(Operator(restored_qpy).data, expected_operator)
