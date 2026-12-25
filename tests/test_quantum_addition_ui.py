import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from qiskit import qpy

from qbed.desktop.main_window import MainWindow


@pytest.fixture(scope="module")
def qapp():
    application = QApplication.instance() or QApplication([])
    yield application
    application.processEvents()


def test_quantum_addition_lab_shows_three_verified_circuits_and_exports(
    qapp, tmp_path, monkeypatch
):
    window = MainWindow(storage_root=tmp_path / "addition-data")
    window.dashboard.quantum_addition_button.click()

    page = window.quantum_addition_lab
    matrix_a = np.array([[1.0, 0.2j], [-0.2j, 0.5]])
    matrix_b = np.array([[0.25, 0.0], [0.0, -0.5j]])
    page.matrix_a.set_matrix(matrix_a)
    page.matrix_b.set_matrix(matrix_b)
    page._build()

    assert QThreadPool.globalInstance().waitForDone(30_000)
    qapp.processEvents()

    result = page.panel_sum.source_pane.circuit
    assert window.stack.currentIndex() == 1
    assert window.matrix_workbench.currentWidget() is page
    assert page.results.count() == 3
    assert page.panel_a.source_pane.circuit is not None
    assert page.panel_b.source_pane.circuit is not None
    assert result is not None
    assert page.panel_sum.preparation_pane.circuit.count_ops() == {"ry": 1}
    assert page.panel_sum.select_pane.circuit.name.startswith("SELECT")
    assert page.panel_sum.unpreparation_pane.circuit.count_ops() == {"ry": 1}
    assert "LCU alpha_C" in page.status.text()
    assert "not a direct encoding" in page.panel_sum.summary.text()
    assert np.allclose(page.panel_sum.matrix_view.to_matrix(), matrix_a + matrix_b)

    png_path = tmp_path / "lcu-sum.png"
    qpy_path = tmp_path / "lcu-sum.qpy"
    page.panel_sum.source_pane.save_png(str(png_path))
    page.panel_sum.save_qpy(str(qpy_path))
    with qpy_path.open("rb") as stream:
        restored = qpy.load(stream)[0]
    assert png_path.stat().st_size > 0
    assert restored.num_qubits == result.num_qubits

    qasm_path = tmp_path / "unsupported-lcu.qasm"
    warnings = []
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(qasm_path), ""),
    )
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *_args, **_kwargs: warnings.append("unsupported QASM2"),
    )
    page.panel_sum.export_qasm_button.click()
    assert not qasm_path.exists()
    assert warnings
    window.close()
