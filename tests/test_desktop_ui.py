import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication
from qiskit import qasm2

from qbed.desktop.main_window import MainWindow
from qbed.desktop.matrix_editor import MatrixTableWidget
from qbed.desktop.matrix_lab import MatrixLabPage


@pytest.fixture(scope="module")
def qapp():
    application = QApplication.instance() or QApplication([])
    yield application
    application.processEvents()


def test_matrix_editor_round_trips_complex_values_and_clipboard(qapp):
    table = MatrixTableWidget(2, 2)
    matrix = np.array([[1 + 2j, -0.5j], [2.0, 3.0]])
    table.set_matrix(matrix)
    assert np.array_equal(table.to_matrix(), matrix)

    QApplication.clipboard().setText("1+2j\t-0.5j\n2\t3")
    table.setCurrentCell(0, 0)
    table._paste_clipboard()
    assert np.array_equal(table.to_matrix(), matrix)


def test_matrix_lab_computes_product_without_blocking_ui(qapp):
    page = MatrixLabPage()
    matrix_a = np.array([[1.0, 2.0j], [3.0, 4.0]])
    matrix_b = np.array([[0.0, 1.0], [-1.0j, 2.0]])
    page.matrix_a.set_matrix(matrix_a)
    page.matrix_b.set_matrix(matrix_b)
    page.operation.setCurrentIndex(page.operation.findData("multiply"))

    page._run_operation()
    assert page.apply_button.isEnabled() is False
    assert QThreadPool.globalInstance().waitForDone(30_000)
    qapp.processEvents()

    assert page.apply_button.isEnabled() is True
    assert np.allclose(page.current_matrix(), matrix_a @ matrix_b)
    assert "A B" in page.properties.toPlainText()


def test_native_window_builds_verifies_and_displays_a_real_circuit(qapp, tmp_path):
    window = MainWindow(storage_root=tmp_path / "desktop-data")
    matrix = np.diag([1.0, 0.5j])
    window.matrix_lab.load_matrix(matrix)
    window.block_lab.refresh_matrix()

    window.block_lab._build()
    assert QThreadPool.globalInstance().waitForDone(30_000)
    qapp.processEvents()

    assert window.stack.count() == 7
    assert window.block_lab._result.status == "verified_within_tolerance"
    assert window.circuit_explorer.source_circuit is not None
    assert window.circuit_explorer.source_pane.text_page.toPlainText()
    assert window.stack.currentIndex() == 3

    png_path = tmp_path / "circuit.png"
    window.circuit_explorer.source_pane.save_png(str(png_path))
    qasm = qasm2.dumps(window.circuit_explorer.source_circuit)
    assert png_path.stat().st_size > 0
    assert qasm2.loads(qasm).num_qubits == window.circuit_explorer.source_circuit.num_qubits

    window.block_lab._save()
    assert window.history_page.table.rowCount() == 1
    window.history_page.table.selectRow(0)
    window.history_page._open()
    assert window.circuit_explorer.metrics.rowCount() == 10
    window.close()
