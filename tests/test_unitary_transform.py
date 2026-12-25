import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from qbed.builders import (
    build_svd_dilation_block_encoding,
    transform_block_encoding,
)
from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.core import BlockEncoding


def _random_unitary(seed, dimension):
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(
        size=(dimension, dimension)
    )
    unitary, _ = np.linalg.qr(raw)
    return unitary


def _transform(source_matrix, left, right, **options):
    source = build_svd_dilation_block_encoding(source_matrix)
    target = left @ source_matrix @ right.conj().T
    return source, target, transform_block_encoding(
        source,
        source_matrix,
        target,
        left,
        right,
        **options,
    )


def _embed_system_operator(operator, system_qubits, total_qubits):
    dimension = 1 << total_qubits
    embedded = np.zeros((dimension, dimension), dtype=np.complex128)
    for column in range(dimension):
        logical_column = sum(
            ((column >> qubit) & 1) << logical_bit
            for logical_bit, qubit in enumerate(system_qubits)
        )
        for logical_row in range(operator.shape[0]):
            row = column
            for logical_bit, qubit in enumerate(system_qubits):
                row &= ~(1 << qubit)
                row |= ((logical_row >> logical_bit) & 1) << qubit
            embedded[row, column] = operator[logical_row, logical_column]
    return embedded


def test_identity_transform_preserves_alpha_registers_and_marks_numeric_exactness():
    matrix = np.array([[0.5, 0.0], [0.0, -0.25]], dtype=np.complex128)
    source_circuit, alpha = build_diagonal_block_encoding(matrix)
    source = BlockEncoding(
        circuit=source_circuit,
        alpha=alpha,
        system_qubits=(0,),
        ancilla_qubits=(1,),
        method_id="identity_source",
        input_shape=matrix.shape,
        exact=True,
        error_bound=0.0,
    )

    result = transform_block_encoding(
        source, matrix, matrix, np.eye(2), np.eye(2)
    )

    assert result.status == "verified_within_tolerance"
    assert result.encoding.alpha == alpha
    assert result.encoding.system_qubits == source.system_qubits
    assert result.encoding.ancilla_qubits == source.ancilla_qubits
    assert result.encoding.exact is False
    assert result.encoding.error_bound is None
    assert result.diagnostics.source_error_bound == 0.0
    assert result.diagnostics.global_phase_ignored is False
    assert result.diagnostics.source_encoding_error_abs < 1e-12
    assert result.diagnostics.source_encoding_error_alpha_normalized == pytest.approx(
        result.diagnostics.source_encoding_error_abs / alpha
    )


def test_noncommuting_complex_transform_checks_daggers_and_temporal_order():
    source_matrix = np.array(
        [[0.2 + 0.3j, -0.4j], [0.1 - 0.2j, -0.25 + 0.1j]],
        dtype=np.complex128,
    )
    left = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2)
    right = np.diag([1.0, 1.0j]).astype(np.complex128)
    source, target, result = _transform(source_matrix, left, right)

    wrong_swapped = right @ source_matrix @ left.conj().T
    wrong_without_right_dagger = left @ source_matrix @ right
    wrong_temporal_order = right.conj().T @ source_matrix @ left
    assert np.linalg.norm(target - wrong_swapped, ord=2) > 0.1
    assert np.linalg.norm(target - wrong_without_right_dagger, ord=2) > 0.1
    assert np.linalg.norm(target - wrong_temporal_order, ord=2) > 0.1
    assert result.status == "verified_within_tolerance"
    assert result.encoding.alpha == source.alpha
    assert result.final_verification.block is not None
    padded_target = np.zeros_like(result.final_verification.block)
    padded_target[:2, :2] = target
    assert np.linalg.norm(
        result.encoding.alpha * result.final_verification.block - padded_target,
        ord=2,
    ) < 1e-10


def test_diagonal_unitaries_and_non_power_of_two_padding():
    source_matrix = np.array(
        [[0.2 + 0.1j, 0.0, -0.15j], [0.0, -0.3, 0.05], [0.1j, 0.0, 0.25]],
        dtype=np.complex128,
    )
    left = np.diag(np.exp(1j * np.array([0.2, -0.5, 0.8])))
    right = np.diag(np.exp(1j * np.array([-0.3, 0.6, 0.1])))

    source, target, result = _transform(source_matrix, left, right)

    assert source.num_qubits == 3
    assert result.status == "verified_within_tolerance"
    assert result.final_verification.block is not None
    padded_target = np.zeros((4, 4), dtype=np.complex128)
    padded_target[:3, :3] = target
    assert np.linalg.norm(
        source.alpha * result.final_verification.block - padded_target, ord=2
    ) < 1e-10
    assert result.diagnostics.final_block_error_abs < 1e-10
    assert result.diagnostics.final_block_error_alpha_normalized == pytest.approx(
        result.diagnostics.final_block_error_abs / source.alpha
    )


def test_noncontiguous_system_qubits_match_direct_little_endian_operator():
    source_matrix = np.array(
        [
            [0.2, 0.1j, 0.0, -0.1],
            [0.0, -0.15j, 0.08, 0.0],
            [0.05, 0.0, 0.25, 0.1j],
            [0.0, -0.03, 0.0, -0.2],
        ],
        dtype=np.complex128,
    )
    canonical = build_svd_dilation_block_encoding(source_matrix)
    reordered_circuit = QuantumCircuit(3)
    reordered_circuit.compose(
        canonical.circuit, qubits=[2, 0, 1], inplace=True
    )
    source = BlockEncoding(
        circuit=reordered_circuit,
        alpha=canonical.alpha,
        system_qubits=(2, 0),
        ancilla_qubits=(1,),
        method_id="reordered_source",
        input_shape=source_matrix.shape,
        exact=canonical.exact,
        error_bound=canonical.error_bound,
    )
    left = _random_unitary(41, 4)
    right = _random_unitary(42, 4)
    target = left @ source_matrix @ right.conj().T

    result = transform_block_encoding(
        source, source_matrix, target, left, right
    )

    left_full = _embed_system_operator(left, source.system_qubits, 3)
    right_full = _embed_system_operator(right, source.system_qubits, 3)
    expected = (
        left_full
        @ Operator(source.circuit).data
        @ right_full.conj().T
    )
    actual = Operator(result.encoding.circuit).data
    assert np.linalg.norm(actual.conj().T @ actual - np.eye(8), ord=2) < 1e-10
    assert np.linalg.norm(actual - expected, ord=2) < 1e-10
    assert result.encoding.system_qubits == (2, 0)
    assert result.encoding.ancilla_qubits == (1,)


def test_scalar_transform_preserves_global_phase_on_zero_qubit_system():
    source_matrix = np.array([[0.5 + 0.25j]])
    left = np.array([[np.exp(0.3j)]])
    right = np.array([[np.exp(-0.2j)]])
    source_circuit, alpha = build_diagonal_block_encoding(source_matrix)
    source = BlockEncoding(
        circuit=source_circuit,
        alpha=alpha,
        system_qubits=(),
        ancilla_qubits=(0,),
        method_id="scalar_source",
        input_shape=source_matrix.shape,
    )
    target = left @ source_matrix @ right.conj().T

    result = transform_block_encoding(
        source, source_matrix, target, left, right
    )

    assert source.system_qubits == ()
    assert result.status == "verified_within_tolerance"
    assert result.diagnostics.global_phase_ignored is False
    assert result.diagnostics.final_block_error_abs < 1e-12


@pytest.mark.parametrize(
    ("left", "right", "message"),
    [
        (np.array([[1.0, 0.0], [0.0, 1.1]]), np.eye(2), "left is not unitary"),
        (np.eye(2), np.array([[1.0, 0.0], [0.0, 1.1]]), "right is not unitary"),
    ],
)
def test_nonunitary_transform_matrices_are_rejected(left, right, message):
    source_matrix = np.diag([0.2, 0.1]).astype(np.complex128)
    source = build_svd_dilation_block_encoding(source_matrix)
    target = left @ source_matrix @ right.conj().T

    with pytest.raises(ValueError, match=message):
        transform_block_encoding(source, source_matrix, target, left, right)


def test_near_unitary_and_approximate_relation_never_claim_exactness():
    source_matrix = np.diag([0.2, 0.1]).astype(np.complex128)
    left = np.diag([1.0, 1.0 + 1e-12]).astype(np.complex128)
    right = np.eye(2, dtype=np.complex128)
    target = np.linalg.solve(left.conj().T, source_matrix)
    target[0, 0] += 1e-11
    source = build_svd_dilation_block_encoding(source_matrix)

    result = transform_block_encoding(
        source,
        source_matrix,
        target,
        left,
        right,
        unitarity_tolerance=1e-10,
        relation_tolerance=1e-9,
        synthesis_tolerance=1e-10,
        verification_tolerance=1e-9,
    )

    assert result.status == "verified_within_tolerance"
    assert result.diagnostics.left_unitarity_residual > 0.0
    assert result.diagnostics.matrix_relation_error_abs > 0.0
    assert result.encoding.exact is False
    assert result.encoding.error_bound is None


def test_incompatible_dimensions_and_matrix_relation_are_rejected():
    source_matrix = np.eye(2, dtype=np.complex128) * 0.25
    source = build_svd_dilation_block_encoding(source_matrix)

    with pytest.raises(ValueError, match="target_matrix has shape"):
        transform_block_encoding(
            source, source_matrix, np.eye(4), np.eye(2), np.eye(2)
        )
    with pytest.raises(ValueError, match="left has shape"):
        transform_block_encoding(
            source, source_matrix, source_matrix, np.eye(4), np.eye(2)
        )
    with pytest.raises(ValueError, match="left.conj\\(\\).T @ target_matrix @ right"):
        transform_block_encoding(
            source, source_matrix, np.zeros((2, 2)), np.eye(2), np.eye(2)
        )

    wrong_shape_encoding = BlockEncoding(
        circuit=source.circuit,
        alpha=source.alpha,
        system_qubits=source.system_qubits,
        ancilla_qubits=source.ancilla_qubits,
        method_id="wrong_shape",
        input_shape=(1, 1),
    )
    with pytest.raises(ValueError, match="input_shape must match"):
        transform_block_encoding(
            wrong_shape_encoding,
            source_matrix,
            source_matrix,
            np.eye(2),
            np.eye(2),
        )

