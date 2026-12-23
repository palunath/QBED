import numpy as np
import pytest
from qiskit import QuantumCircuit

from qbed.visualization import circuit_text, matrix_heatmap, matrix_text


def test_complex_matrix_visualization_preserves_parts():
    matrix = np.array([[1 + 2j, 0], [0, -0.5j]])

    text = matrix_text(matrix)
    figure = matrix_heatmap(matrix, component="imaginary")

    assert "1+2j" in text[0][0]
    assert len(figure.data) == 1
    assert np.array_equal(np.asarray(figure.data[0].z), matrix.imag)


def test_visualization_rejects_unknown_component_and_bounds_circuit_text():
    with pytest.raises(ValueError, match="component"):
        matrix_heatmap(np.eye(2), component="phase")
    circuit = QuantumCircuit(1)
    circuit.h(0)
    text = circuit_text(circuit, max_characters=10)

    assert len(text) > 10
    assert text.endswith("... output truncated ...")
