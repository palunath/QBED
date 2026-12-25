import numpy as np

from qbed.discovery import analyze_matrix
from qbed.web.new_experiment import _d2_input_compatible


def test_exact_d2_interface_uses_builder_admissibility():
    near_diagonal = np.array([[1.0, 1e-14], [0.0, 0.5]])
    properties = analyze_matrix(near_diagonal)

    assert _d2_input_compatible(
        near_diagonal,
        properties,
        mode="exact",
        tolerance=0.0,
    ) is False
    assert _d2_input_compatible(
        near_diagonal,
        properties,
        mode="approximate",
        tolerance=1e-14,
    ) is True


def test_exact_d2_interface_accepts_exact_diagonal_matrix():
    matrix = np.diag([1.0, -0.5])

    assert _d2_input_compatible(
        matrix,
        analyze_matrix(matrix),
        mode="exact",
        tolerance=0.0,
    ) is True
