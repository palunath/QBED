import numpy as np
import pytest
from qiskit import transpile
from qiskit.quantum_info import Operator

from qbed.builders.d2_diagonal import build_diagonal_block_encoding


def _encoded_block(circuit, matrix_dimension):
    system_qubits = (matrix_dimension - 1).bit_length()
    padded_dimension = 1 << system_qubits
    unitary = Operator(circuit).data
    return unitary[:padded_dimension, :padded_dimension]


def _padded_target(matrix, alpha):
    system_qubits = (matrix.shape[0] - 1).bit_length()
    padded_dimension = 1 << system_qubits
    target = np.zeros((padded_dimension, padded_dimension), dtype=complex)
    target[: matrix.shape[0], : matrix.shape[1]] = matrix / alpha
    return target


@pytest.mark.parametrize("dimension", [1, 2, 3, 4, 8, 16])
def test_complex_diagonal_block_encoding_and_padding(dimension):
    diagonal = np.linspace(-0.75, 0.9, dimension) + 1j * np.linspace(
        0.15, -0.2, dimension
    )
    matrix = np.diag(diagonal)

    circuit, alpha = build_diagonal_block_encoding(matrix)

    assert circuit.num_qubits == (dimension - 1).bit_length() + 1
    assert set(circuit.count_ops()).issubset({"ry", "rz", "cx", "x"})
    assert np.allclose(
        _encoded_block(circuit, dimension),
        _padded_target(matrix, alpha),
        atol=1e-12,
        rtol=1e-12,
    )
    unitary = Operator(circuit).data
    assert np.allclose(unitary.conj().T @ unitary, np.eye(len(unitary)), atol=1e-12)


def test_zero_matrix_has_zero_block_and_finite_normalization():
    circuit, alpha = build_diagonal_block_encoding(np.zeros((3, 3)))

    assert alpha == 1.0
    assert np.array_equal(_encoded_block(circuit, 3), np.zeros((4, 4)))


def test_negative_identity_and_one_by_one_case():
    circuit, alpha = build_diagonal_block_encoding(np.array([[-1.0]]))

    assert alpha == 1.0
    assert circuit.num_qubits == 1
    assert np.allclose(_encoded_block(circuit, 1), [[-1.0]], atol=1e-15)


def test_zero_negative_zero_and_coefficients_near_one():
    zero_circuit, zero_alpha = build_diagonal_block_encoding(
        np.diag([-0.0, 0.0])
    )
    near_one = np.diag([1.0, np.nextafter(1.0, 0.0)])
    near_one_circuit, near_one_alpha = build_diagonal_block_encoding(near_one)

    assert zero_alpha == 1.0
    assert np.array_equal(_encoded_block(zero_circuit, 2), np.zeros((2, 2)))
    assert np.allclose(
        _encoded_block(near_one_circuit, 2),
        _padded_target(near_one, near_one_alpha),
        atol=1e-15,
        rtol=0.0,
    )


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[1.0, 0.0], [0.0, 1e-8]]),
        np.array([[1.0, 0.0], [0.0, 1e-16]]),
        np.array([[1.0, 0.0], [0.0, 1e-17]]),
        np.array([[1.0, 0.0], [0.0, np.nextafter(0.0, 1.0)]]),
    ],
)
def test_small_nonzero_coefficients_are_reported_when_float64_loses_relative_accuracy(
    matrix,
):
    circuit, alpha, report = build_diagonal_block_encoding(
        matrix, return_report=True
    )

    assert alpha == 1.0
    assert report.mode == "exact"
    assert report.truncated_entries == ()
    assert np.allclose(
        _encoded_block(circuit, 2),
        _padded_target(matrix, alpha),
        atol=1e-15,
        rtol=1e-12,
    )
    if matrix[1, 1] <= 1e-17:
        assert any("relative rotation-reconstruction error" in warning for warning in report.numerical_warnings)


def test_complex_coefficients_are_not_cast_to_real():
    matrix = np.diag([0.5 + 0.25j, -0.2j])

    circuit, alpha = build_diagonal_block_encoding(matrix)

    assert np.allclose(
        _encoded_block(circuit, 2),
        _padded_target(matrix, alpha),
        atol=1e-12,
        rtol=1e-12,
    )


def test_normalization_underflow_is_reported_even_when_ratio_becomes_zero():
    matrix = np.diag([1e308, 1e-20])

    _, alpha, report = build_diagonal_block_encoding(matrix, return_report=True)

    assert alpha == 1e308
    assert any("underflowed to zero during normalization" in warning for warning in report.numerical_warnings)


def test_large_and_small_diagonal_coefficients_keep_underflow_visible():
    matrix = np.diag([1e300, 1e-5])
    circuit, alpha, report = build_diagonal_block_encoding(
        matrix, return_report=True
    )
    verification = Operator(circuit).data
    block = verification[:2, :2]

    assert alpha == 1e300
    assert any("rotation-reconstruction error" in warning for warning in report.numerical_warnings)
    assert np.isfinite(block).all()


def test_approximate_mode_reports_entry_and_rotation_truncations():
    matrix = np.array([[1.0, 1e-5], [1e-5, 0.99999]])

    circuit, alpha, report = build_diagonal_block_encoding(
        matrix,
        mode="approximate",
        tolerance=1e-4,
        rotation_tolerance=0.01,
        return_report=True,
    )

    assert alpha == 1.0
    assert report.truncated_entries == ((0, 1), (1, 0))
    assert report.input_error_frobenius_bound == pytest.approx(
        np.sqrt(2 * (1e-5) ** 2)
    )
    assert report.input_error_spectral_upper_bound == report.input_error_frobenius_bound
    assert report.omitted_rotations
    assert report.rotation_operator_error_bound == pytest.approx(
        sum(item.operator_distance_bound for item in report.omitted_rotations)
    )
    for rotation in report.omitted_rotations:
        assert rotation.operator_distance_bound == pytest.approx(
            2.0 * abs(np.sin(rotation.angle / 4.0))
        )
    omitted_keys = [
        (rotation.family, rotation.walsh_index)
        for rotation in report.omitted_rotations
    ]
    assert len(omitted_keys) == len(set(omitted_keys))
    assert set(circuit.count_ops()).issubset({"ry", "rz", "cx", "x"})


def test_approximate_mode_can_truncate_small_diagonal_coefficients():
    circuit, alpha, report = build_diagonal_block_encoding(
        np.diag([1.0, 1e-5]),
        mode="approximate",
        tolerance=1e-4,
        return_report=True,
    )

    assert alpha == 1.0
    assert report.truncated_entries == ((1, 1),)
    assert report.input_error_spectral_upper_bound == pytest.approx(1e-5)
    assert np.allclose(_encoded_block(circuit, 2), np.diag([1.0, 0.0]))


@pytest.mark.parametrize(
    "matrix",
    [
        np.ones((2, 3)),
        np.empty((0, 0)),
        np.array([[1.0, 1e-20], [0.0, 1.0]]),
        np.array([[np.nan]]),
        np.array([[np.inf]]),
        np.array([["not numeric"]]),
    ],
)
def test_invalid_matrices_are_rejected(matrix):
    with pytest.raises((TypeError, ValueError)):
        build_diagonal_block_encoding(matrix)


def test_modes_and_tolerances_are_validated():
    with pytest.raises(ValueError, match="mode"):
        build_diagonal_block_encoding(np.eye(2), mode="unknown")
    with pytest.raises(ValueError, match="tolerance"):
        build_diagonal_block_encoding(np.eye(2), mode="exact", tolerance=1e-8)
    with pytest.raises(ValueError, match="rotation_tolerance"):
        build_diagonal_block_encoding(
            np.eye(2), mode="exact", rotation_tolerance=1e-8
        )
    with pytest.raises(ValueError, match="finite and non-negative"):
        build_diagonal_block_encoding(
            np.eye(2), mode="approximate", tolerance=float("nan")
        )


def test_complex_modulus_overflow_is_rejected_explicitly():
    with pytest.raises(OverflowError, match="modulus"):
        build_diagonal_block_encoding(np.array([[complex(1.7e308, 1.7e308)]]))


def test_required_gate_basis_transpiles_and_preserves_block():
    matrix = np.diag([0.75 + 0.2j, -0.5, 0.0])
    circuit, alpha = build_diagonal_block_encoding(matrix)

    transpiled = transpile(
        circuit,
        basis_gates=["ry", "rz", "cx", "x"],
        optimization_level=0,
        seed_transpiler=0,
    )

    assert set(transpiled.count_ops()).issubset({"ry", "rz", "cx", "x"})
    assert np.allclose(
        _encoded_block(transpiled, 3),
        _padded_target(matrix, alpha),
        atol=1e-12,
        rtol=1e-12,
    )


def test_controlled_circuit_respects_qiskit_little_endian_control_order():
    matrix = np.diag([1.0, -0.25])
    circuit, _ = build_diagonal_block_encoding(matrix)
    controlled = circuit.control(1)
    controlled_operator = Operator(controlled).data
    original_operator = Operator(circuit).data

    expected = np.eye(2 * len(original_operator), dtype=complex)
    for basis_index in range(len(original_operator)):
        for column in range(len(original_operator)):
            expected[2 * basis_index + 1, 2 * column + 1] = original_operator[
                basis_index, column
            ]

    assert np.allclose(controlled_operator, expected, atol=1e-12)
