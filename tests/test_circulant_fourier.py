import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qbed.builders import (
    build_circulant_block_encoding,
    build_circulant_block_encoding_from_column,
    build_fourier_circuit,
    circulant_eigenvalues,
    diagonalize_circulant,
    fourier_matrix,
    validate_circulant_matrix,
)


def _circulant(first_column):
    column = np.asarray(first_column, dtype=np.complex128)
    indices = np.arange(column.size)
    return column[(indices[:, None] - indices[None, :]) % column.size]


def _complex_column(dimension):
    indices = np.arange(dimension, dtype=np.float64)
    return (
        0.13 * (indices + 1)
        + 0.07j * ((indices**2 % 5) - 2)
        - 0.03 * np.roll(indices, 1)
    ).astype(np.complex128)


@pytest.mark.parametrize("dimension", [2, 4, 8])
def test_fourier_circuit_operator_matches_signed_dft_in_qiskit_bit_order(dimension):
    num_qubits = dimension.bit_length() - 1
    circuit = build_fourier_circuit(num_qubits)
    inverse = circuit.inverse()
    expected = fourier_matrix(dimension)

    # Operator is compared directly, not up to phase. Logical system bit zero
    # is Qiskit's least-significant bit, so this also catches bit permutations.
    actual = Operator(circuit).data
    actual_inverse = Operator(inverse).data
    assert np.linalg.norm(actual - expected, ord=2) < 1e-12
    assert np.linalg.norm(actual_inverse - expected.conj().T, ord=2) < 1e-12
    assert np.linalg.norm(actual.conj().T @ actual - np.eye(dimension), ord=2) < 1e-12


def test_one_by_one_circulant_uses_no_system_qubits_and_keeps_ancilla():
    result = build_circulant_block_encoding(np.array([[0.3 + 0.2j]]))

    assert result.status == "verified_within_tolerance"
    assert result.encoding.system_qubits == ()
    assert result.encoding.ancilla_qubits == (0,)
    assert result.fourier_circuit.num_qubits == 0
    assert result.encoding.alpha == pytest.approx(abs(0.3 + 0.2j))
    assert result.final_verification.block is not None
    assert result.final_verification.block.shape == (1, 1)


@pytest.mark.parametrize("dimension", [2, 4, 8])
def test_circulant_fourier_diagonalization_and_singular_values(dimension):
    column = _complex_column(dimension)
    matrix = _circulant(column)
    result = diagonalize_circulant(matrix)
    expected_eigenvalues = np.fft.fft(column)
    expected_singular_values = np.sort(np.abs(expected_eigenvalues))[::-1]

    assert np.allclose(
        result.fourier_matrix @ matrix @ result.fourier_matrix.conj().T,
        np.diag(expected_eigenvalues),
        atol=1e-12,
        rtol=1e-12,
    )
    assert np.allclose(
        result.fourier_matrix.conj().T
        @ np.diag(expected_eigenvalues)
        @ result.fourier_matrix,
        matrix,
        atol=1e-12,
        rtol=1e-12,
    )
    assert np.allclose(result.singular_values, expected_singular_values)
    assert np.allclose(
        result.singular_values,
        np.linalg.svd(matrix, compute_uv=False),
        atol=1e-12,
        rtol=1e-12,
    )
    assert np.allclose(circulant_eigenvalues(column), expected_eigenvalues)
    assert result.diagonalization_error_abs < 1e-12
    assert result.reconstruction_error_abs < 1e-12


@pytest.mark.parametrize("dimension", [2, 4, 8])
def test_circulant_encoding_order_partition_and_independent_verification(dimension):
    column = _complex_column(dimension)
    matrix = _circulant(column)
    result = build_circulant_block_encoding(matrix)

    assert result.status == "verified_within_tolerance"
    assert result.encoding.alpha == result.diagonal_encoding.alpha
    assert result.encoding.exact is False
    assert result.encoding.error_bound is None
    assert result.encoding.system_qubits == tuple(range(dimension.bit_length() - 1))
    assert result.encoding.ancilla_qubits == (dimension.bit_length() - 1,)
    assert result.source_verification.status == "verified_within_tolerance"
    assert result.final_verification.status == "verified_within_tolerance"
    assert result.transpiled_verification.status == "verified_within_tolerance"
    assert result.diagnostics.global_phase_ignored is False
    assert result.diagnostics.final_block_error_abs < 1e-10
    assert result.diagnostics.transpiled_block_error_abs < 1e-10
    assert result.diagnostics.composition_error_alpha_normalized == pytest.approx(
        result.diagnostics.composition_error_abs / result.encoding.alpha
    )
    assert (
        result.diagnostics.conditional_error_bound.status
        == "conditional_not_certified"
    )
    assert result.resources.source_size == result.encoding.circuit.size()
    assert result.resources.transpiled_size == result.transpiled_circuit.size()
    assert result.resources.transpilation_seconds >= 0.0
    assert result.encoding.parameters

    # With system qubits in low-to-high order, system operations are
    # I_ancilla tensor F in Qiskit's little-endian full-unitary matrix.
    fourier = fourier_matrix(dimension)
    full_fourier = np.kron(np.eye(2), fourier)
    source_operator = Operator(result.diagonal_encoding.circuit).data
    expected_full_operator = (
        full_fourier.conj().T @ source_operator @ full_fourier
    )
    actual_full_operator = Operator(result.encoding.circuit).data
    assert np.linalg.norm(
        actual_full_operator - expected_full_operator, ord=2
    ) < 1e-12


def test_matrix_and_first_column_entry_points_agree():
    column = _complex_column(4)
    matrix_result = build_circulant_block_encoding(_circulant(column))
    column_result = build_circulant_block_encoding_from_column(column)

    assert matrix_result.encoding.alpha == column_result.encoding.alpha
    assert np.allclose(
        Operator(matrix_result.encoding.circuit).data,
        Operator(column_result.encoding.circuit).data,
        atol=1e-12,
        rtol=1e-12,
    )


def test_complex_nonhermitian_circulant_matrix_is_supported():
    column = np.array([0.4 + 0.1j, -0.2j, 0.05 + 0.3j, -0.1], dtype=complex)
    matrix = _circulant(column)
    assert not np.allclose(matrix, matrix.conj().T)

    result = build_circulant_block_encoding(matrix)

    assert result.status == "verified_within_tolerance"
    assert result.final_verification.block is not None
    assert np.allclose(
        result.encoding.alpha * result.final_verification.block,
        matrix,
        atol=1e-10,
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    ("column", "expected_alpha_min", "expected_alpha"),
    [
        ([0, 0, 0, 0], 0.0, 1.0),
        ([1, 0, 0, 0], 1.0, 1.0),
        ([0, 1, 0, 0], 1.0, 1.0),
    ],
)
def test_zero_identity_and_cyclic_shift_preserve_normalization(
    column, expected_alpha_min, expected_alpha
):
    result = build_circulant_block_encoding_from_column(column)

    assert result.diagnostics.alpha_min == pytest.approx(expected_alpha_min)
    assert result.encoding.alpha == pytest.approx(expected_alpha)
    assert result.final_verification.status == "verified_within_tolerance"
    assert result.encoding.error_bound is None
    assert result.encoding.exact is False


def test_constant_amplitude_zero_autocorrelation_example_has_flat_spectrum():
    column = np.array([1, 1, 1, -1], dtype=np.complex128)
    eigenvalues = circulant_eigenvalues(column)
    autocorrelations = np.array(
        [
            sum(
                column[index] * np.conj(column[(index - shift) % column.size])
                for index in range(column.size)
            )
            for shift in range(column.size)
        ]
    )

    assert np.allclose(np.abs(column), 1.0)
    assert np.allclose(autocorrelations[1:], 0.0, atol=1e-12)
    assert np.allclose(np.abs(eigenvalues), np.sqrt(column.size))
    result = build_circulant_block_encoding_from_column(column)
    assert result.status == "verified_within_tolerance"
    assert result.diagnostics.alpha_min == pytest.approx(2.0)
    assert result.encoding.alpha == pytest.approx(2.0)


def test_approximate_diagonal_stage_reports_source_error_and_conditional_bound():
    eigenvalues = np.array([1.0, 0.001, 0.5, -0.3j], dtype=np.complex128)
    column = np.fft.ifft(eigenvalues)
    result = build_circulant_block_encoding_from_column(
        column,
        diagonal_mode="approximate",
        diagonal_tolerance=0.01,
    )

    assert result.diagonal_encoding.exact is False
    assert result.diagnostics.source_error_bound_abs is not None
    assert result.diagnostics.source_encoding_error_abs > 0.0
    assert result.diagnostics.source_encoding_error_alpha_normalized == pytest.approx(
        result.diagnostics.source_encoding_error_abs / result.encoding.alpha
    )
    assert (
        result.diagnostics.conditional_error_bound.measured_error_covered is True
    )


def test_approximate_structure_is_reported_but_never_projected_for_construction():
    matrix = _circulant(_complex_column(4))
    perturbed = matrix.copy()
    perturbed[0, 0] += 1e-9
    validation = validate_circulant_matrix(perturbed, tolerance=1e-8)

    assert validation.exact_circulant is False
    assert validation.within_tolerance is True
    assert validation.residual_spectral_norm_abs > 0.0
    with pytest.raises(ValueError, match="exactly circulant"):
        build_circulant_block_encoding(perturbed)


def test_incompatible_dimensions_and_dense_limit_are_rejected():
    with pytest.raises(ValueError, match="power of two"):
        build_circulant_block_encoding(np.eye(3))
    with pytest.raises(ValueError, match="power of two"):
        build_circulant_block_encoding_from_column([1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="configured limit"):
        build_circulant_block_encoding_from_column(
            [1.0, 0.0], max_dense_qubits=1
        )
    with pytest.raises(ValueError, match="needs 10 qubits"):
        build_circulant_block_encoding_from_column(np.zeros(512))


def test_non_finite_inputs_and_invalid_fourier_sizes_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        build_circulant_block_encoding_from_column([1.0, np.inf])
    with pytest.raises(ValueError, match="positive power of two"):
        fourier_matrix(6)


def test_inputs_losing_precision_in_complex128_conversion_are_rejected():
    first_column = np.array([2**53 + 1, 0], dtype=np.int64)

    with pytest.raises(ValueError, match="would change its values"):
        build_circulant_block_encoding_from_column(first_column)
